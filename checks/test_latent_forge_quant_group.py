"""CPU native quantized Krea 2 ring + grouped prefix correction parity."""
import json
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.families.quant import _quantize_one
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
from fizgig.krea2.offloading import BlockSwapConfig, LoRAStreamOffloader
from fizgig.krea2 import refined_int4_runtime as rt
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_internal import _cases


@pytest.fixture(autouse=True)
def single_thread():
    n=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def _pack_q4(module):
    m,n=module.weight.shape
    assert n%64==0
    # Quantize in the actual H64-rotated coordinate system. Synthetic
    # weights only; archive loader and GPU Triton are not exercised.
    w=rt.rotate(module.weight.detach().float()).reshape(m,n//64,64)
    scale=(w.abs().amax(-1).clamp_min(1e-6)/7).bfloat16()
    codes=(w/scale.float()[...,None]).round().clamp(-7,7).add(7).to(torch.uint8).reshape(m,n)
    packed=torch.cat(((codes[:,::2]|(codes[:,1::2]<<4)).flatten(),
                      scale.contiguous().view(torch.uint8).flatten()))
    rt.install(module,packed,dict(codec=rt.NAME,shape=[m,n],group=64),backend="torch")


def _make(precision):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cfg=SingleMMDiTConfig(features=64,tdim=16,txtdim=16,heads=4,multiplier=2,
                 layers=8,patch=2,channels=2,bias=True,txtlayers=1,txtheads=1,txtkvheads=1)
        model=SingleStreamDiT(cfg,attn_mode="torch",split_attn=False).eval().requires_grad_(False)
        driver=get("krea2").load_driver()
        for block in model.blocks:
            for m in block.modules():
                if type(m) is nn.Linear:
                    if precision=="int8":
                        _quantize_one(m,driver,"int8",torch.device("cpu"))
                    else:
                        _pack_q4(m)
        wrapped={}
        # One resident block and one streamed block; earliest boundary 4,
        # streamed suffix contains two blocks for the ring-size comparison.
        for i in (4,7):
            name=f"blocks.{i}.mlp.down"
            layer=LoRALinear(model.blocks[i].mlp.down)
            layer.add("lora",2,2.,True)
            model.blocks[i].mlp.down=layer
            wrapped[name]=layer
        model.eval()
    b=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped=wrapped),device="cpu")
    cond={"hidden_states":torch.randn(1,3,1,16,generator=torch.Generator().manual_seed(13)),
          "attention_mask":torch.tensor([[True,True,False]])}
    return b,tuple(wrapped),2,cond


@pytest.mark.parametrize("precision",["int8","refined_int4"])
@pytest.mark.parametrize("ring",[1,2])
def test_quantized_grouped_prefix_streaming(precision,ring,monkeypatch):
    b,names,channels,cond=_make(precision)
    model=b.model
    group=FactorGroup.create(b,names)
    base=group.pack(b)
    ds=random_factor_directions(base,count=8,seed=82)
    bank=_cases((b,names,channels,cond),8100,24)
    weights={n:p.clone() for n,p in model.state_dict().items()}
    buffers={n:t.clone() for n,t in model.named_buffers()}
    def run(predict):
        return solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],predict,
                           scheme="one_sided",step=.25,damping=.001,radius=8.,
                           gate=LossGate(.002,.10))
    reference=run(group.predictor(b))
    edit=base+.25
    pred=group.predictor(b)(edit,bank[0])
    model.enable_block_swap(4,BlockSwapConfig(torch.device("cpu"),supports_backward=False,
                            h2d_only=True,ring_size=ring,match_classic_vram=False))
    model.switch_block_swap_for_inference()
    off=model.offloader
    assert isinstance(off,LoRAStreamOffloader)
    assert off.stream_idx==[1,3,5,7]
    b=FamilyBackend(b.network,device="cpu")
    group=FactorGroup.create(b,names)
    bank=_cases((b,names,channels,cond),8100,24)
    masters={i:t.clone() for i,t in off.cpu_flat.items()}
    loads=[]
    submit=off.copier.submit
    def observed(key,*args,**kwargs):
        loads.append(key)
        return submit(key,*args,**kwargs)
    monkeypatch.setattr(off.copier,"submit",observed)
    assert torch.equal(group.predictor(b)(edit,bank[0]),pred)
    with group.prefix_predictor(b) as p:
        assert p.prefix.boundary==4
        assert torch.equal(p(edit,bank[0]),pred)
        loads.clear()
        assert torch.equal(p(edit,bank[0]),pred)
        assert all(i>=4 for i in loads)
        assert len(loads)==(2 if ring==1 else 0)
    def measured(cached):
        start=dict(off.transfers)
        t=time.perf_counter()
        if cached:
            with group.prefix_predictor(b) as p:
                result=run(p)
                hits=p.prefix.hits
        else:
            result=run(group.predictor(b))
            hits=0
        return result,dict(**{k:v-start[k] for k,v in off.transfers.items()},
                           hits=hits,seconds=time.perf_counter()-t)
    full,a=measured(False)
    cached,z=measured(True)
    for result in (full,cached):
        assert torch.equal(result.factor,reference.factor)
        assert result.selection==reference.selection and result.confirmation==reference.confirmation
        assert result.accepted==reference.accepted
    assert 0<z["h2d_bytes"]<a["h2d_bytes"]
    assert z["d2h_bytes"]==a["d2h_bytes"]==0
    assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
    assert all(torch.equal(t,weights[n]) for n,t in model.state_dict().items())
    assert all(torch.equal(t,buffers[n]) for n,t in model.named_buffers())
    assert torch.equal(group.pack(b),base)
    assert all(p.grad is None for p in model.parameters())
    print("LATENT_FORGE_QUANT_GROUP "+json.dumps(dict(precision=precision,ring=ring,
          accepted=cached.accepted,full=a,cached=z),sort_keys=True))


def test_quantized_group_budget_fallback_and_rollback(monkeypatch):
    b,names,channels,cond=_make("refined_int4")
    model=b.model
    group=FactorGroup.create(b,names)
    base=group.pack(b)
    model.enable_block_swap(4,BlockSwapConfig(torch.device("cpu"),supports_backward=False,
                           h2d_only=True,ring_size=2,match_classic_vram=False))
    model.switch_block_swap_for_inference()
    off=model.offloader
    b=FamilyBackend(b.network,device="cpu")
    bank=_cases((b,names,channels,cond),8200,2)
    edit=base+.25
    expected=group.predictor(b)(edit,bank[0])
    with group.prefix_predictor(b,max_cache_bytes=1) as p:
        assert torch.equal(p(edit,bank[0]),expected)
        assert p.prefix.retained_bytes==0
        assert torch.equal(p(edit,bank[0]),expected)
        assert p.prefix.fallbacks==1 and p.prefix.hits==0
    with group.prefix_predictor(b,max_cache_bytes=0) as p:
        assert not p.validation_source_major
        assert torch.equal(p(edit,bank[0]),expected)
        assert p.prefix.fallbacks==1 and p.prefix.captures==0
    masters={i:t.clone() for i,t in off.cpu_flat.items()}
    with group.prefix_predictor(b) as p:
        p(base,bank[0])
        def fail(*args,**kwargs):
            raise RuntimeError("injected grouped forward failure")
        monkeypatch.setattr(model.blocks[7],"forward",fail)
        with pytest.raises(RuntimeError,match="injected grouped"):
            p(edit,bank[0])
        assert p.prefix.closed and p.prefix.cache is None
    assert off.epoch_ring_poisoned
    for name,part in group.unpack(base).items():
        factor=b.network.wrapped[name].adapters[b.adapter_name][1].weight
        assert torch.equal(factor,part)
    assert all(torch.equal(t,masters[i]) for i,t in off.cpu_flat.items())
