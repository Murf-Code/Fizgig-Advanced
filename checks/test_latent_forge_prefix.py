"""Exact frozen-prefix reuse tests; no block-swap or GPU claims."""
import time
import json
from types import SimpleNamespace

import pytest
import torch

from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_krea2_global_replay import _tiny_dit
from test_latent_forge_internal import _cases, _loss, internal_anima
from test_anima_background_thinning import tiny


@pytest.fixture
def late():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        dit=_tiny_dit(layers=8,patch=2).requires_grad_(False)
        name="blocks.6.mlp.down"
        layer=LoRALinear(dit.blocks[6].mlp.down)
        layer.add("lora",2,2.,True)
        dit.blocks[6].mlp.down=layer
        dit.eval()
    backend=FamilyBackend(SimpleNamespace(dit=dit,driver=get("krea2").load_driver(),
                                           wrapped={name:layer}),device="cpu")
    cond={"hidden_states":torch.randn(1,3,1,16,generator=torch.Generator().manual_seed(13)),
          "attention_mask":torch.tensor([[True,True,False]])}
    return backend,name,2,cond


def test_prefix_exact_parity_budget_and_invalidation(late):
    b,name,_,_=late
    base=b.read_factor(name)
    c,d=_cases(late,5000,2)
    candidate=base+.5
    full=b.predict(c,target_name=name,candidate=candidate)
    snapshot={n:p.clone() for n,p in b.model.state_dict().items()}
    with b.prefix_predictor(name) as p:
        assert p.boundary==6
        assert torch.equal(p(base,c),b.predict(c,target_name=name,candidate=base))
        assert p.retained_bytes>0
        assert sum(x is not None for x in p.cache.block_inputs)==1
        assert torch.equal(p(candidate,c),full)
        assert p.hits==1 and p.captures==1
        assert torch.equal(p(candidate,d),b.predict(d,target_name=name,candidate=candidate))
        assert p.captures==2
        d.state["xt"].add_(.25)
        assert torch.equal(p(candidate,d),b.predict(d,target_name=name,candidate=candidate))
        assert p.captures==3
        size=p.retained_bytes
    assert p.retained_bytes==0 and p.cache is None
    with pytest.raises(ValueError,match="closed"):
        p(base,c)
    with b.prefix_predictor(name,max_cache_bytes=size-1) as p:
        assert torch.equal(p(candidate,d),b.predict(d,target_name=name,candidate=candidate))
        assert p.retained_bytes==0
        assert torch.equal(p(base,d),b.predict(d,target_name=name,candidate=base))
        assert p.fallbacks==1 and p.hits==0
    assert all(torch.equal(t,snapshot[n]) for n,t in b.model.state_dict().items())


@pytest.mark.parametrize("family", ["anima", "anima_29b"])
def test_anima_prefix_parity_and_solver(internal_anima,family):
    b,name,channels,cond=internal_anima
    b=FamilyBackend(SimpleNamespace(dit=b.model,driver=get(family).load_driver(),
                                    wrapped=b.network.wrapped),device="cpu")
    fixture=(b,name,channels,cond)
    base=b.read_factor(name)
    c,d=_cases(fixture,5000,2)
    edited=base+.5
    state={n:t.clone() for n,t in b.model.state_dict().items()}
    with b.prefix_predictor(name) as p:
        assert p.boundary==1
        assert torch.equal(p(base,c),b.predict(c,target_name=name,candidate=base))
        assert torch.equal(p(edited,c),b.predict(c,target_name=name,candidate=edited))
        assert p.hits==1 and p.retained_bytes>0
        assert torch.equal(p(edited,d),b.predict(d,target_name=name,candidate=edited))
        assert p.captures==2
        d.state["t"].mul_(.5)
        assert torch.equal(p(edited,d),b.predict(d,target_name=name,candidate=edited))
        assert p.captures==3
        size=p.retained_bytes
    assert p.cache is None and p.retained_bytes==0
    with b.prefix_predictor(name,max_cache_bytes=size-1) as p:
        assert torch.equal(p(base,d),b.predict(d,target_name=name,candidate=base))
        assert torch.equal(p(edited,d),b.predict(d,target_name=name,candidate=edited))
        assert p.hits==0 and p.fallbacks==1
    bank=_cases(fixture,5200,24)
    directions=random_factor_directions(base,count=8,seed=82)
    counts=[0]*len(b.model.blocks)
    def hook(i):
        def observe(*args):
            counts[i]+=1
        return observe
    handles=[block.register_forward_hook(hook(i)) for i,block in enumerate(b.model.blocks)]
    def run(predict):
        counts[:]=[0]*len(counts)
        start=time.perf_counter()
        result=solve_cycle(base,directions,bank[:4],bank[12:18],bank[18:24],predict,
                           scheme="one_sided",step=.25,damping=.001,radius=8.,
                           gate=LossGate(.002,.10))
        return result,list(counts),time.perf_counter()-start
    try:
        full,normal,t1=run(b.predictor(name))
        with b.prefix_predictor(name) as p:
            cached,reused,t2=run(p)
            hits,peak=p.hits,p.peak_retained_bytes
    finally:
        for h in handles:h.remove()
    assert torch.equal(full.factor,cached.factor)
    assert full.selection==cached.selection and full.confirmation==cached.confirmation
    assert full.accepted==cached.accepted
    assert hits>=32
    assert reused[0]==normal[0]-hits and reused[1:]==normal[1:]
    assert all(torch.equal(t,state[n]) for n,t in b.model.state_dict().items())
    print("LATENT_FORGE_ANIMA_PREFIX "+json.dumps(dict(family=family,accepted=cached.accepted,
          full_blocks=sum(normal),cached_blocks=sum(reused),hits=hits,cache_bytes=peak,
          full_seconds=t1,cached_seconds=t2),sort_keys=True))


def test_prefix_unsupported_family_fallback():
    from test_latent_forge_groups import _backend,_bank
    b=_backend()
    c=_bank(b)[0]
    base=b.read_factor("left")
    with b.prefix_predictor("left") as p:
        assert p.boundary is None
        assert torch.equal(p(base,c),b.predict(c,target_name="left",candidate=base))
        assert p.fallbacks==1 and p.captures==0


def test_prefix_group_earliest_boundary_and_alias_guard(late):
    from fizgig.training.latent_forge.prefix import PrefixPredictor
    b,name,_,_=late
    # Setup second module before starting a cache session.
    early="blocks.2.mlp.down"
    layer=LoRALinear(b.model.blocks[2].mlp.down)
    layer.add("lora",2,2.,True)
    b.model.blocks[2].mlp.down=layer
    b.model.eval()
    b.network.wrapped[early]=layer
    c=_cases(late,5100,1)[0]
    edits={name:b.read_factor(name),early:b.read_factor(early)}
    with PrefixPredictor(b,(name,early),max_cache_bytes=64*1024*1024) as p:
        assert p.boundary==2
        assert torch.equal(p.predict_edits(edits,c),b.predict_many(c,edits))
        edited={k:v+.3 for k,v in edits.items()}
        assert torch.equal(p.predict_edits(edited,c),b.predict_many(c,edited))
        assert p.hits==1
        with pytest.raises(ValueError,match="declared target"):
            p.predict_edits({name:edits[name]},c)
    b.network.wrapped["blocks.0.alias"]=layer
    with pytest.raises(ValueError,match="canonical"):
        PrefixPredictor(b,("blocks.0.alias",),max_cache_bytes=10000)


def test_prefix_solver_exact_result_and_block_work(late):
    b,name,_,_=late
    base=b.read_factor(name)
    bank=_cases(late,6000,24)
    directions=random_factor_directions(base,count=8,seed=82)
    counts=[0]*len(b.model.blocks)
    def hook(i):
        def observe(*args):
            counts[i]+=1
        return observe
    handles=[block.register_forward_hook(hook(i)) for i,block in enumerate(b.model.blocks)]
    def run(predict):
        counts[:]=[0]*len(counts)
        start=time.perf_counter()
        r=solve_cycle(base,directions,bank[:4],bank[12:18],bank[18:24],predict,
                      scheme="one_sided",step=.25,damping=.001,radius=8.,
                      gate=LossGate(.002,.10))
        return r,list(counts),time.perf_counter()-start
    try:
        full,normal,t1=run(b.predictor(name))
        with b.prefix_predictor(name) as p:
            cached,reused,t2=run(p)
            hits,peak=p.hits,p.peak_retained_bytes
    finally:
        for h in handles:h.remove()
    assert torch.equal(full.factor,cached.factor)
    assert full.accepted==cached.accepted and full.confirmation==cached.confirmation
    assert full.selection==cached.selection
    assert hits>=32
    assert all(reused[i]==normal[i]-hits for i in range(6))
    assert reused[6:]==normal[6:]
    final=_cases(late,6100,12)
    loss=_loss(b,name,cached.factor,final)
    print("LATENT_FORGE_PREFIX "+json.dumps(dict(accepted=cached.accepted,loss=loss,
          full_blocks=sum(normal),cached_blocks=sum(reused),hits=hits,cache_bytes=peak,
          full_seconds=t1,cached_seconds=t2),sort_keys=True))
    assert torch.equal(b.read_factor(name),base)
    assert all(p.grad is None for p in b.model.parameters())
