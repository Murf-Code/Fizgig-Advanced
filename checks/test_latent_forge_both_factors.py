"""Explicit A/B transactions, cold-start directions and joint learning controls."""
from types import SimpleNamespace
import json
import math
import time

import pytest
import torch
from torch import nn

from fizgig.families.driver import FamilyDriver
from fizgig.families.lora import LoRALinear
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.directions import paired_factor_directions
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.lora_edit import LossGate
from test_latent_forge_prefix import late
from test_latent_forge_internal import internal_anima, _cases
from test_anima_background_thinning import tiny


class TwoInputDriver(FamilyDriver):
    def block_of(self,name):
        return name

    def latent_forge_case(self,dit,latents,generator,**kwargs):
        x=latents.flatten(1)
        return {"x":x},x@torch.tensor([[1.],[2.]]),"controlled_readout",1.

    def predict(self,dit,state,cond):
        return dit(state["x"])


def _controlled():
    layer=LoRALinear(nn.Linear(2,1,bias=False))
    layer.base.weight.data.zero_()
    layer.base.requires_grad_(False)
    layer.add("lora",1,1.,True,A=torch.tensor([[1.,0.]]),B=torch.ones(1,1))
    model=nn.Sequential(layer).eval()
    b=FamilyBackend(SimpleNamespace(dit=model,driver=TwoInputDriver(),wrapped={"0":layer}),device="cpu")
    bank=[b.make_case(torch.tensor(v).reshape(1,2,1,1),{},source_id=str(i),seed=i)
          for i,v in enumerate([(1.,1.),(-1.,2.),(2.,-1.),(-2.,-2.),
                                (1.,3.),(-1.,-3.),(2.,2.),(-2.,1.)])]
    return b,bank


def test_joint_a_b_learns_missing_input_direction_and_restores():
    b,bank=_controlled()
    group=FactorGroup.both(b,["0"])
    base=group.pack(b)
    assert group.names==(("0","A"),"0")
    assert torch.equal(base,torch.tensor([1.,0.,1.]))
    assert len(b.targets())==1 and len(b.targets(include_down=True))==2
    # A-only changes affect native prediction once B is nonzero.
    assert not torch.equal(b.predict(bank[0]),b.predict(bank[0],target_name=("0","A"),candidate=torch.ones(1,2)))
    assert torch.equal(group.pack(b),base)
    ds=tuple(torch.eye(3,dtype=torch.float64))
    result=solve_cycle(base,ds,bank[:4],bank[4:6],bank[6:],group.predictor(b),
                       step=.01,damping=1e-5,radius=4.,gate=LossGate(.01,.05))
    assert result.accepted
    edits=group.unpack(result.factor)
    torch.testing.assert_close(edits["0"]@edits[("0","A")],torch.tensor([[1.,2.]]),atol=.002,rtol=.002)
    # No possible fixed-B solution can reproduce a nonzero second input.
    fixed=b.predict(bank[0],target_name="0",candidate=torch.tensor([[3.]]))
    assert fixed.item()==3.
    pure=b.make_case(torch.tensor([0.,1.]).reshape(1,2,1,1),{},source_id="orthogonal",seed=99)
    assert b.predict(pure,target_name="0",candidate=torch.tensor([[100.]])).item()==0.
    assert torch.equal(group.pack(b),base)
    with pytest.raises(ValueError,match="native"):
        b.predict_many(bank[0],{("0","A"):torch.ones(1,2),"0":torch.ones(1,1,dtype=torch.float64)})
    assert torch.equal(group.pack(b),base)
    with pytest.raises(ValueError,match="factor address"):
        b.read_factor(("0","B"))
    with pytest.raises(MemoryError,match="budget"):
        FactorGroup.both(b,["0"],max_elements=2)
    original=b.model.forward
    def fail(*args,**kwargs):
        raise RuntimeError("injected A/B transaction failure")
    b.model.forward=fail
    try:
        with pytest.raises(RuntimeError,match="injected"):
            group.predictor(b)(result.factor,bank[0])
    finally:
        b.model.forward=original
    assert torch.equal(group.pack(b),base)


def test_cold_start_avoids_silent_A_and_balanced_warm_basis():
    b,bank=_controlled()
    group=FactorGroup.both(b,["0"])
    base=group.pack(b)
    cold=base.clone()
    cold[-1]=0.
    a_only=cold.clone()
    a_only[:2]+=5.
    assert torch.equal(group.predictor(b)(cold,bank[0]),group.predictor(b)(a_only,bank[0]))
    ds=paired_factor_directions(group,cold,count=1,seed=12)
    assert torch.count_nonzero(ds[0][:2])==0 and abs(float(ds[0][-1]))==1.
    ds=paired_factor_directions(group,base,count=3,seed=12)
    q=torch.stack(ds,dim=1)
    torch.testing.assert_close(q.T@q,torch.eye(3,dtype=torch.float64),atol=1e-12,rtol=1e-12)
    assert torch.count_nonzero(q[:2]) and torch.count_nonzero(q[-1:])
    assert torch.equal(group.pack(b),base)


@pytest.mark.parametrize("fixture_name",["late","internal_anima"])
def test_native_joint_warm_start_comparison(request,fixture_name):
    fixture=request.getfixturevalue(fixture_name)
    b,name,_,_=fixture
    group=FactorGroup.both(b,[name])
    packed=group.pack(b)
    a,zero_b=tuple(group.unpack(packed).values())
    g=torch.Generator().manual_seed(109)
    warm=(.1*torch.randn(zero_b.shape,generator=g)).to(zero_b.dtype)
    start=torch.cat((a.flatten(),warm.flatten()))
    state={n:p.clone() for n,p in b.model.state_dict().items()}
    def mse(pred,factor,cases):
        return sum(float((pred(factor,c).double()-c.target.double()).square().mean())*c.loss_weight
                   for c in cases)/len(cases)
    for seed in (9400,9500):
        bank=_cases(fixture,seed,24)
        unseen=_cases(fixture,seed+300,12)
        wide=_cases(fixture,seed+600,12,lo=.2,hi=.8)
        opts=dict(step=.25,damping=.001,radius=4.,scheme="one_sided",gate=LossGate(.002,.10))
        initial=mse(group.predictor(b),start,unseen)
        broad=mse(group.predictor(b),start,wide)
        records=[]
        ds=paired_factor_directions(group,start,count=8,seed=seed)
        ref=solve_cycle(start,ds,bank[:4],bank[12:18],bank[18:],group.predictor(b),**opts)
        for method in ("fixed_b","joint"):
            t=time.perf_counter()
            if method=="fixed_b":
                with b.prefix_predictor(name) as p:
                    r=solve_cycle(warm,random_factor_directions(warm,count=8,seed=seed+1),
                                  bank[:4],bank[12:18],bank[18:],p,**opts)
                    hits=p.hits
                candidate=torch.cat((a.flatten(),r.factor.flatten()))
            else:
                with group.prefix_predictor(b) as p:
                    assert p.prefix.boundary==b.driver.latent_forge_prefix_boundary(b.model,(name,))
                    r=solve_cycle(start,ds,bank[:4],bank[12:18],bank[18:],p,**opts)
                    hits=p.prefix.hits
                assert torch.equal(ref.factor,r.factor)
                assert ref.selection==r.selection and ref.confirmation==r.confirmation
                candidate=r.factor
            elapsed=time.perf_counter()-t
            loss=mse(group.predictor(b),candidate,unseen)
            broad_loss=mse(group.predictor(b),candidate,wide)
            assert math.isfinite(loss) and math.isfinite(broad_loss)
            print("LATENT_FORGE_BOTH_FACTORS "+json.dumps(dict(family=fixture_name,seed=seed,method=method,
                  accepted=r.accepted,initial=initial,loss=loss,broad_initial=broad,broad_loss=broad_loss,
                  seconds=elapsed,hits=hits,a_changed=not torch.equal(candidate[:a.numel()],a.flatten())),
                  sort_keys=True))
        assert torch.equal(group.pack(b),packed)
        assert all(torch.equal(t,state[n]) for n,t in b.model.state_dict().items())
        assert all(p.grad is None for p in b.model.parameters())

