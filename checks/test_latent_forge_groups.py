"""Shared multi-module correction transaction and group solver qualification."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families.driver import FamilyDriver
from fizgig.families.lora import LoRALinear
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.lora_edit import LossGate


class PairModel(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("left","right"):
            layer = LoRALinear(nn.Linear(1,1,bias=False))
            layer.base.weight.data.zero_()
            layer.base.requires_grad_(False)
            layer.add("lora",1,1.,True,A=torch.ones(1,1),B=torch.zeros(1,1))
            setattr(self,name,layer)
        self.fail = False

    def forward(self,x):
        if self.fail:
            raise RuntimeError("injected multi-factor forward failure")
        return torch.cat([self.left(x),self.right(x)],dim=-1)


class PairDriver(FamilyDriver):
    def block_of(self,name):
        return name

    def latent_forge_case(self,dit,latents,generator,**kwargs):
        x=latents.flatten(1)
        return {"x":x},torch.cat([2*x,-3*x],dim=-1),"pair_fixture",1.

    def predict(self,dit,state,cond):
        assert not torch.is_grad_enabled()
        return dit(state["x"])


def _backend():
    model=PairModel().eval()
    return FamilyBackend(SimpleNamespace(dit=model,driver=PairDriver(),
                                         wrapped={"left":model.left,"right":model.right}),device="cpu")


def _bank(backend):
    return [backend.make_case(torch.tensor([[[[float(i+1)]]]]),{},source_id=str(i),seed=i)
            for i in range(6)]


def test_group_learns_two_modules_in_one_shared_solve():
    backend=_backend()
    group=FactorGroup.create(backend,["left","right"])
    base=group.pack(backend)
    bank=_bank(backend)
    result=solve_cycle(base,torch.eye(2),bank[:2],bank[2:4],bank[4:],group.predictor(backend),
                       step=.01,damping=1e-5,radius=5.,gate=LossGate(.01,.02))
    assert result.accepted
    torch.testing.assert_close(result.factor,torch.tensor([2.,-3.]),atol=1e-3,rtol=1e-3)
    assert torch.equal(group.pack(backend),base)
    assert all(p.grad is None for p in backend.model.parameters())


def test_group_transaction_restores_all_factors_on_error():
    backend=_backend()
    group=FactorGroup.create(backend,["left","right"])
    base=group.pack(backend)
    case=_bank(backend)[0]
    baseline=backend.predict(case)
    changed=group.predictor(backend)(torch.tensor([2.,-3.]),case)
    assert not torch.equal(baseline,changed)
    assert torch.equal(group.pack(backend),base)
    backend.model.fail=True
    with pytest.raises(RuntimeError,match="injected"):
        group.predictor(backend)(torch.tensor([2.,-3.]),case)
    assert torch.equal(group.pack(backend),base)
    with pytest.raises(ValueError,match="native"):
        backend.predict_many(case,{"left":torch.ones(1,1),"right":torch.ones(1,1,dtype=torch.float64)})
    assert torch.equal(group.pack(backend),base)


def test_group_budget_dtype_and_alias_guards():
    backend=_backend()
    with pytest.raises(MemoryError,match="budget"):
        FactorGroup.create(backend,["left","right"],max_elements=1)
    with pytest.raises(ValueError,match="unique"):
        FactorGroup.create(backend,["left","left"])
    with pytest.raises(ValueError,match="unsupported"):
        FactorGroup.create(backend,["not-a-module"])
    group=FactorGroup.create(backend,["left","right"])
    with pytest.raises(ValueError,match="packed"):
        group.unpack(torch.ones(2,dtype=torch.float64))
    backend.model.right.adapters["lora"][1].double()
    with pytest.raises(ValueError,match="mixed"):
        FactorGroup.create(backend,["left","right"])
    backend.network.wrapped["alias"]=backend.model.left
    with pytest.raises(ValueError,match="aliased"):
        backend.predict_many(_bank(backend)[0],{"left":torch.ones(1,1),"alias":torch.ones(1,1)})
    assert torch.count_nonzero(backend.read_factor("left"))==0
