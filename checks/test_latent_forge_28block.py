"""28-block miniature Krea 2: equal exposure and approximately equal wall-time.

Same native INT8 model, fixed A, one late B factor, four discovery sources for
ALL arms, same independent selection/confirmation, unseen low/broad noise.
No assertions of optimizer superiority; report rejection as zero update.
Compare resident execution only here: streaming is not a fair control unless
the conventional optimizer also gets a compatible streaming implementation.
"""
import json
import math
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families.lora import LoRALinear
from fizgig.families.quant import _quantize_one
from fizgig.families.registry import get
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle, screen_candidates
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.latent_forge.directions import activation_directions
from fizgig.training.lora_edit import LossGate
from fizgig.training.muon_me import MuonME
from test_latent_forge_internal import _cases, _loss

GATE=LossGate(.002,.10)


def _model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg=SingleMMDiTConfig(features=16,tdim=16,txtdim=16,heads=1,multiplier=2,
            layers=28,patch=2,channels=2,bias=True,txtlayers=1,txtheads=1,txtkvheads=1)
        model=SingleStreamDiT(cfg,attn_mode="torch",split_attn=False).eval().requires_grad_(False)
        driver=get("krea2").load_driver()
        for block in model.blocks:
            for m in block.modules():
                if type(m) is nn.Linear:
                    _quantize_one(m,driver,"int8",torch.device("cpu"))
        name="blocks.24.mlp.down"
        layer=LoRALinear(model.blocks[24].mlp.down)
        layer.add("lora",2,2.,True)
        model.blocks[24].mlp.down=layer
        model.eval()
    backend=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped={name:layer}),device="cpu")
    cond={"hidden_states":torch.randn(1,3,1,16,generator=torch.Generator().manual_seed(13)),
          "attention_mask":torch.tensor([[True,True,False]])}
    return backend,name,2,cond


def _train_control(b,name,base,bank,kind,budget,gate_reserve):
    factor=b.network.wrapped[name].adapters[b.adapter_name][1].weight
    saved=factor.detach().clone()
    opt=MuonME([factor],lr=.03,weight_decay=0.) if kind=="muon_me" else torch.optim.AdamW([factor],lr=.03,weight_decay=0.)
    # Use exactly the same four discovery sources. Reserve the actual
    # cached validation duration observed in the paired analytical arm.
    # Full-forward probe timing would grossly overestimate validation cost
    # on a 28-block late edit and starve the conventional optimizer.
    available=max(0.,budget-gate_reserve)
    train_start=time.perf_counter()
    candidates=[]
    steps=0
    mark=1
    try:
        with torch.no_grad():
            factor.copy_(base)
        while steps<512 and time.perf_counter()-train_start<available:
            c=bank[steps%4]
            with torch.enable_grad():
                prediction=b.driver.predict(b.model,c.state,c.conditioning)
                loss=(prediction.double()-c.target.double()).square().mean()*c.loss_weight
                (g,)=torch.autograd.grad(loss,factor)
            factor.grad=g
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps+=1
            elapsed=time.perf_counter()-train_start
            if mark<=2 and elapsed>=available*mark/3:
                candidates.append((steps,factor.detach().cpu().clone()))
                while mark<=2 and elapsed>=available*mark/3:
                    mark+=1
        if steps and (not candidates or candidates[-1][0]!=steps):
            candidates.append((steps,factor.detach().cpu().clone()))
    finally:
        factor.grad=None
        with torch.no_grad():
            factor.copy_(saved)
    # Give conventional candidates the same exact prefix acceleration at
    # validation (not training); compare optimization, not gate scheduling.
    with b.prefix_predictor(name) as p:
        result=screen_candidates(base,candidates,bank[12:18],bank[18:24],p,gate=GATE)
    return result,steps


@pytest.mark.parametrize("seed",[9100,9200,9300])
def test_28_block_matched_time(seed):
    n=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fixture=_model(seed)
        b,name,_,_=fixture
        base=b.read_factor(name)
        bank=_cases(fixture,seed,24)
        final=_cases(fixture,seed+10000,12)
        broad=_cases(fixture,seed+20000,12,lo=.2,hi=.8)
        state={k:v.clone() for k,v in b.model.state_dict().items()}
        initial=_loss(b,name,base,final)
        broad_initial=_loss(b,name,base,broad)
        counts=[0]*28
        def hook(i):
            def observe(*args):
                counts[i]+=1
            return observe
        handles=[m.register_forward_hook(hook(i)) for i,m in enumerate(b.model.blocks)]
        budget=gate_reserve=None
        try:
            for method in ("random_uncached","random_cached","activation_cached","muon_me","adamw"):
                counts[:]=[0]*28
                start=time.perf_counter()
                hits=steps=0
                if method in ("muon_me","adamw"):
                    result,steps=_train_control(b,name,base,bank,method,budget,gate_reserve)
                else:
                    ds=(activation_directions(b,name,base,bank[:4],count=8) if method=="activation_cached"
                        else random_factor_directions(base,count=8,seed=seed+82))
                    kwargs=dict(scheme="one_sided",step=.25,damping=.001,radius=8.,gate=GATE)
                    if method=="random_uncached":
                        result=solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],b.predictor(name),**kwargs)
                        uncached=result
                        uncached_counts=list(counts)
                    else:
                        with b.prefix_predictor(name) as p:
                            validation_started=[]
                            selection_ids={c.source_id for c in bank[12:18]}
                            def measured_predict(factor,case):
                                if not validation_started and case.source_id in selection_ids:
                                    validation_started.append(time.perf_counter())
                                return p(factor,case)
                            measured_predict.validation_source_major=p.validation_source_major
                            result=solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],measured_predict,**kwargs)
                            hits=p.hits
                            if method=="random_cached":
                                gate_reserve=time.perf_counter()-validation_started[0]
                                # If selection rejects, reserve additional
                                # confirmation work for a control that passes.
                                if result.confirmation is None:
                                    gate_reserve*=1.5
                        if method=="random_cached":
                            assert torch.equal(result.factor,uncached.factor)
                            assert result.selection==uncached.selection and result.confirmation==uncached.confirmation
                            assert all(counts[i]==uncached_counts[i]-hits for i in range(24))
                            assert counts[24:]==uncached_counts[24:]
                elapsed=time.perf_counter()-start
                if method=="random_cached":
                    budget=elapsed
                block_calls=sum(counts)
                loss=_loss(b,name,result.factor,final)
                wide=_loss(b,name,result.factor,broad)
                assert math.isfinite(loss) and math.isfinite(wide)
                assert all(torch.equal(t,state[k]) for k,t in b.model.state_dict().items())
                assert all(p.grad is None for p in b.model.parameters())
                print("LATENT_FORGE_28BLOCK "+json.dumps(dict(seed=seed,method=method,
                    accepted=result.accepted,initial=initial,loss=loss,broad_initial=broad_initial,
                    broad_loss=wide,seconds=elapsed,wall_target=budget if method in ("muon_me","adamw") else None,
                    steps=steps,block_calls=block_calls,cache_hits=hits,
                    validation_reserve=gate_reserve if method in ("muon_me","adamw") else None),sort_keys=True))
        finally:
            for h in handles:h.remove()
    finally:
        torch.set_num_threads(n)
