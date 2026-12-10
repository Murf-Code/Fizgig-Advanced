"""Streaming subspace learning inside nonlinear model-family blocks.

Teacher-free runs are research measurements, not acceptance-guaranteed
regressions. Controlled reference recovery separately checks a deliberately
representable intervention without giving the solver original factor values.
"""
from dataclasses import replace
from types import SimpleNamespace
import math
import time

import pytest
import torch

from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.training.lora_edit import LossGate
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.solvers import (
    directional_response, subspace_update, streaming_subspace_update,
    random_factor_directions, combine_directions,
)
from test_krea2_global_replay import _tiny_dit
from test_anima_background_thinning import tiny


def test_streamed_normal_equations_match_dense_weighted_response():
    g = torch.Generator().manual_seed(24)
    base = torch.randn(3, 2, generator=g, dtype=torch.float64)
    directions = random_factor_directions(base, count=4, seed=19)
    # Mixed output shapes and weights test the exact objective normalization.
    cases = [SimpleNamespace(features=torch.randn(n, 2, generator=g, dtype=torch.float64),
                             target=torch.randn(n, 3, generator=g, dtype=torch.float64),
                             loss_weight=w) for n,w in [(7, .1), (5, 2.), (9, .8)]]

    def predict(b, case):
        return torch.tanh(case.features @ b.T)

    def vector(b):
        return torch.cat([predict(b, c).flatten() * math.sqrt(c.loss_weight / c.target.numel())
                          for c in cases])
    target = torch.cat([c.target.flatten() * math.sqrt(c.loss_weight / c.target.numel())
                        for c in cases])
    prediction, j = directional_response(vector, base, directions, step=.01)
    dense = subspace_update(j, target-prediction, damping=.01, radius=.9)
    # A budget that can fit the largest case but cannot fit the full bank.
    budget = max(c.target.numel() for c in cases)*len(directions)
    streamed = streaming_subspace_update(predict, base, directions, cases, step=.01,
                                         damping=.01, radius=.9, max_response_elements=budget)
    torch.testing.assert_close(streamed, dense, atol=1e-12, rtol=1e-12)
    with pytest.raises(MemoryError, match="per-case"):
        streaming_subspace_update(predict, base, directions, cases, max_response_elements=budget-1)


def test_random_basis_is_orthonormal_and_preserves_rng():
    base = torch.zeros(8, 3)
    rng = torch.random.get_rng_state().clone()
    a = random_factor_directions(base, count=8, seed=8)
    b = random_factor_directions(base, count=8, seed=8)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    q = torch.stack([x.flatten() for x in a], dim=1)
    torch.testing.assert_close(q.T @ q, torch.eye(8,dtype=q.dtype), atol=1e-12,rtol=1e-12)


@pytest.fixture
def internal_krea():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = _tiny_dit(layers=2, patch=2).requires_grad_(False)
        name = "blocks.1.mlp.down"
        layer = LoRALinear(model.blocks[1].mlp.down)
        layer.add("lora", 2, 2., True)
        model.blocks[1].mlp.down = layer
        model.eval()
    backend = FamilyBackend(SimpleNamespace(dit=model,driver=get("krea2").load_driver(),
                                            wrapped={name:layer}), device="cpu")
    cond = {"hidden_states":torch.randn(1,3,1,16,generator=torch.Generator().manual_seed(13)),
            "attention_mask":torch.tensor([[True,True,False]])}
    return backend, name, 2, cond


@pytest.fixture
def internal_anima(tiny):
    model, _ = tiny
    model.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        name = "blocks.1.mlp.layer2"
        layer = LoRALinear(model.blocks[1].mlp.layer2)
        layer.add("lora", 2, 2., True)
        model.blocks[1].mlp.layer2 = layer
        model.eval()
    backend = FamilyBackend(SimpleNamespace(dit=model,driver=get("anima").load_driver(),
                                            wrapped={name:layer}), device="cpu")
    return backend, name, 16, {}


def _cases(fixture,start,count,lo=.02,hi=.12):
    backend,_,channels,cond = fixture
    g = torch.Generator().manual_seed(800+start)
    template = torch.linspace(-1.5,2.,channels).reshape(1,channels,1,1).expand(1,channels,8,8)
    return [backend.make_case(template+.3*torch.randn(template.shape,generator=g),cond,
                              source_id=f"internal-{start+i}",seed=9000+start+i,min_t=lo,max_t=hi)
            for i in range(count)]


def _loss(backend,name,factor,cases):
    return sum(float((backend.predict(c,target_name=name,candidate=factor).double()-c.target.double()).square().mean())
               *c.loss_weight for c in cases)/len(cases)


def _trial(fixture,bank,dirs,base,*,gate=LossGate(.002,.10),radius=8.,step=.25):
    backend,name,_,_ = fixture
    return solve_cycle(base,dirs,bank[:12],bank[12:18],bank[18:24],
                       backend.predictor(name),step=step,damping=.001,radius=radius,
                       gate=gate,max_directions=len(dirs))


@pytest.mark.parametrize("model_fixture",["internal_krea","internal_anima"])
def test_internal_teacher_free_learning_measurement(request,model_fixture):
    fixture = request.getfixturevalue(model_fixture)
    backend,name,_,_ = fixture
    b = backend.read_factor(name)
    assert torch.count_nonzero(b)==0
    initial = {n:t.clone() for n,t in backend.model.state_dict().items()}
    dirs = random_factor_directions(b,count=8,seed=82)
    # Low-noise experiment is fixed in advance. Broad noise is an untouched
    # stress evaluation, not a selection set. Rejection is a valid finding.
    started = time.perf_counter()
    trial = _trial(fixture,_cases(fixture,0,24),dirs,b)
    final = _cases(fixture,100,12)
    broad = _cases(fixture,200,12,lo=.2,hi=.8)
    before,after = _loss(backend,name,b,final),_loss(backend,name,trial.factor,final)
    wide_before,wide_after = _loss(backend,name,b,broad),_loss(backend,name,trial.factor,broad)
    print(f"LATENT_FORGE_INTERNAL family={model_fixture} accepted={trial.accepted} "
          f"initial={before:.6f} final={after:.6f} broad_initial={wide_before:.6f} "
          f"broad_final={wide_after:.6f} seconds={time.perf_counter()-started:.3f}")
    assert math.isfinite(after) and math.isfinite(wide_after)
    if trial.accepted:
        assert trial.confirmation["passed"] and not torch.equal(trial.factor,b)
    else:
        assert torch.equal(trial.factor,b)
    assert all(torch.equal(t,initial[n]) for n,t in backend.model.state_dict().items())
    assert all(p.grad is None for p in backend.model.parameters())


@pytest.mark.parametrize("model_fixture",["internal_krea","internal_anima"])
def test_internal_controlled_reference_recovery(request,model_fixture):
    fixture = request.getfixturevalue(model_fixture)
    backend,name,_,_ = fixture
    base = backend.read_factor(name)
    directions = random_factor_directions(base,count=8,seed=93)
    # Planted correction in the declared subspace: test numerical/correctness
    # capability, NOT ability to discover arbitrary damage or learn a concept.
    coeff = torch.randn(8,generator=torch.Generator().manual_seed(94),dtype=torch.float64)
    coeff *= 1.5/coeff.norm()
    healthy = combine_directions(base,directions,coeff)

    def references(start,n):
        return [replace(c,target=backend.predict(c,target_name=name,candidate=healthy))
                for c in _cases(fixture,start,n,lo=.2,hi=.8)]

    bank = references(300,24)
    result = _trial(fixture,bank,directions,base,gate=LossGate(.01,.05),radius=4.,step=.1)
    final = references(400,12)
    before,after = _loss(backend,name,base,final),_loss(backend,name,result.factor,final)
    print(f"LATENT_FORGE_REFERENCE family={model_fixture} accepted={result.accepted} "
          f"initial={before:.8f} final={after:.8f}")
    assert before>0
    assert result.accepted, result.selection
    assert after<.8*before
    assert torch.equal(backend.read_factor(name),base)
    assert all(p.grad is None for p in backend.model.parameters())
