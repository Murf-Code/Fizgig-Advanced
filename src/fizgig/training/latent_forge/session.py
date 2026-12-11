"""Durable research cycle state, exact resume, and native family LoRA export.

No pickle, optimizer state, base weights, latent banks or GPU caches in a
checkpoint. The caller supplies a content identity for the base and inputs.
Each cycle uses distinct sources across the entire session, not just its own
three splits. A rejected cycle advances the source ledger but not the factors.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from fizgig.training.numerical_safety import save_finite_safetensors
from fizgig.training.lora_edit import LossGate
from .adaptive import adaptive_directions
from .controller import solve_cycle
from .family_backend import factor_address


def _layout(backend,group):
    catalog={t.name:t for t in backend.targets(include_down=True)}
    return [{"path":factor_address(k)[0],"slot":factor_address(k)[1],
             "shape":list(catalog[k].shape),"dtype":str(catalog[k].dtype),
             "scale":catalog[k].scale} for k in group.names]


@dataclass(frozen=True)
class SessionConfig:
    seed:int=42
    directions:int=8
    reuse:int=3
    history_limit:int=4
    step:float=.25
    damping:float=.001
    radius:float=4.
    min_gain:float=.002
    max_regression:float=.10
    max_basis_elements:int=2_000_000
    max_response_elements:int=2_000_000
    max_cache_bytes:int=64*1024*1024

    def __post_init__(self):
        if (not isinstance(self.seed,int) or not isinstance(self.directions,int)
            or not 1<=self.directions<=32 or not isinstance(self.reuse,int)
            or not 0<=self.reuse<self.directions or not isinstance(self.history_limit,int)
            or not 0<=self.history_limit<=32):
            raise ValueError("invalid session direction configuration")
        for v in (self.step,self.damping,self.radius):
            if not math.isfinite(v) or v<=0:
                raise ValueError("invalid session solver configuration")
        for v in (self.min_gain,self.max_regression):
            if not math.isfinite(v) or not 0<=v<1:
                raise ValueError("invalid session gate")
        for v in (self.max_basis_elements,self.max_response_elements,self.max_cache_bytes):
            if not isinstance(v,int) or v<0:
                raise ValueError("invalid session memory budget")


class ForgeSession:
    def __init__(self,backend,group,*,identity,config=SessionConfig()):
        if not isinstance(identity,str) or not identity.strip():
            raise ValueError("base/input identity required")
        if backend.adapter_name!="lora":
            raise ValueError("session requires the standard lora adapter")
        self.backend,self.group,self.identity,self.config=backend,group,identity,config
        self.layout=_layout(backend,group)
        self.original=group.pack(backend)
        self.factor=self.original.clone()
        self.history=[]
        self.used=set()
        self.cycle=0
        self.accepted=0

    def _check(self):
        if _layout(self.backend,self.group)!=self.layout or not torch.equal(self.original,self.group.pack(self.backend)):
            raise ValueError("isolated model adapter baseline changed; recreate session")

    def _mask(self):
        mask=torch.ones(self.factor.numel(),dtype=torch.bool)
        edits=self.group.unpack(self.factor)
        offset=0
        for key,size in zip(self.group.names,self.group.sizes):
            path,slot=factor_address(key)
            if slot==0:
                b=edits.get(path)
                if b is None:
                    b=self.backend.read_factor(path)
                if not torch.count_nonzero(b):
                    mask[offset:offset+size]=False
            offset+=size
        return mask

    def advance(self,discovery,selection,confirmation,*,solver=None):
        self._check()
        banks=tuple(tuple(x) for x in (discovery,selection,confirmation))
        ids=[c.source_id for bank in banks for c in bank]
        if any(not bank for bank in banks) or len(ids)!=len(set(ids)) or self.used.intersection(ids):
            raise ValueError("fresh disjoint sources required for every session cycle")
        cfg=self.config
        if solver is not None:
            result=solver(self,*banks)
            if result.factor.shape!=self.factor.shape or result.factor.dtype!=self.factor.dtype or not torch.isfinite(result.factor).all():
                raise ValueError("invalid research solver result")
            if not result.accepted and not torch.equal(result.factor,self.factor):
                raise ValueError("rejected solver result changed factors")
        else:
            ds=adaptive_directions(self.factor,self.history,count=cfg.directions,
                 reuse=cfg.reuse,seed=cfg.seed+self.cycle,max_basis_elements=cfg.max_basis_elements,
                 active_mask=self._mask())
            with self.group.prefix_predictor(self.backend,max_cache_bytes=cfg.max_cache_bytes) as predict:
                result=solve_cycle(self.factor,ds,*banks,predict,step=cfg.step,damping=cfg.damping,
                     radius=cfg.radius,gate=LossGate(cfg.min_gain,cfg.max_regression),
                     max_directions=cfg.directions,max_response_elements=cfg.max_response_elements,
                     scheme="one_sided")
        if result.accepted:
            delta=result.factor.double()-self.factor.double()
            self.history=([delta]+self.history)[:cfg.history_limit]
            self.factor=result.factor.clone()
            self.accepted+=1
        self.used.update(ids)
        self.cycle+=1
        return result

    def save(self,path):
        self._check()
        meta={"version":1,"identity":self.identity,"layout":self.layout,
              "config":vars(self.config),"cycle":self.cycle,"accepted":self.accepted,
              "used":sorted(self.used)}
        tensors={"original":self.original.contiguous(),"factor":self.factor.contiguous()}
        tensors.update({f"history.{i}":d.contiguous() for i,d in enumerate(self.history)})
        save_finite_safetensors(tensors,str(path),metadata={"latent_forge":json.dumps(meta,sort_keys=True)})

    @classmethod
    def load(cls,path,backend,group,*,identity):
        with safe_open(str(path),framework="pt",device="cpu") as f:
            meta=json.loads((f.metadata() or {}).get("latent_forge","null"))
            if not isinstance(meta,dict) or meta.get("version")!=1 or meta.get("identity")!=identity:
                raise ValueError("checkpoint identity or version mismatch")
            obj=cls(backend,group,identity=identity,config=SessionConfig(**meta["config"]))
            if meta["layout"]!=obj.layout:
                raise ValueError("checkpoint factor layout mismatch")
            keys=set(f.keys())
            if not {"original","factor"}<=keys:
                raise ValueError("checkpoint missing factors")
            hs=keys-{"original","factor"}
            if len(hs)>obj.config.history_limit or hs!={f"history.{i}" for i in range(len(hs))}:
                raise ValueError("checkpoint history mismatch")
            original,factor=f.get_tensor("original"),f.get_tensor("factor")
            group.unpack(original)
            group.unpack(factor)
            if not torch.equal(original,obj.original):
                raise ValueError("checkpoint baseline mismatch")
            hist=[f.get_tensor(f"history.{i}") for i in range(len(hs))]
            if any(h.shape!=factor.shape or h.dtype!=torch.float64 or not torch.isfinite(h).all() for h in hist):
                raise ValueError("checkpoint invalid history")
            cycle,accepted,used=meta["cycle"],meta["accepted"],meta["used"]
            if (type(cycle)!=int or type(accepted)!=int or not 0<=accepted<=cycle
                or len(hist)!=min(accepted,obj.config.history_limit)
                or not isinstance(used,list) or any(not isinstance(s,str) or not s for s in used)
                or len(set(used))!=len(used) or len(used)<3*cycle):
                raise ValueError("checkpoint invalid progress")
            obj.factor,obj.history,obj.cycle,obj.accepted,obj.used=factor,hist,cycle,accepted,set(used)
            return obj

    def export(self,path):
        """Export full selected module pairs with native family key format."""
        from fizgig.families.lorafile import family_keys
        self._check()
        desc=self.backend.driver.description
        if desc is None:
            raise ValueError("export requires a described model family")
        edits=self.group.unpack(self.factor)
        sd={}
        for name in dict.fromkeys(factor_address(k)[0] for k in self.group.names):
            a=edits.get((name,"A"))
            b=edits.get(name)
            if a is None: a=self.backend.read_factor((name,"A"))
            if b is None: b=self.backend.read_factor(name)
            scale=self.backend.network.wrapped[name].scales[self.backend.adapter_name]
            ka,kb,kal=family_keys(desc,name)
            sd[ka]=a.contiguous()
            sd[kb]=b.contiguous()
            sd[kal]=torch.tensor(float(scale*a.shape[0]))
        if desc.lora.save_fused:
            sd=self.backend.driver.export_lora_state_dict(sd)
        save_finite_safetensors(sd,str(path),metadata={"ss_training_method":"latent_forge",
             "latent_forge_identity":self.identity,"latent_forge_cycles":str(self.cycle)})
