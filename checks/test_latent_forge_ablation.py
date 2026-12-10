"""Paired miniature solver ablation; benchmark, not a superiority assertion.

Each method sees identical source splits and fixed A, optimizes one internal
B factor, and passes the same selection/confirmation policy. Measure forward
counts and elapsed CPU time. Backward compute proxy = 2 forward units
(in addition to its training forward); this is NOT measured FLOPs/time.
"""
import json
import math
import time

import pytest
import torch

from fizgig.training.latent_forge.controller import solve_cycle, screen_candidates
from fizgig.training.latent_forge.directions import activation_directions, random_line_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from fizgig.training.muon_me import MuonME
from test_latent_forge_internal import internal_krea, internal_anima, _cases, _loss
from test_anima_background_thinning import tiny


GATE = LossGate(.002,.10)


def _baseline(backend,name,base,bank,*,steps,kind="muon_me",wall_budget=None):
    """Fixed-A conventional training control on the same native forward.

    A retains requires_grad so the native LoRA arithmetic path does not change;
    autograd.grad requests B only. Restore all state before candidate screening.
    """
    b = backend.network.wrapped[name].adapters[backend.adapter_name][1].weight
    old = b.detach().clone()
    opt = (MuonME([b],lr=.03,weight_decay=0.) if kind=="muon_me"
           else torch.optim.AdamW([b],lr=.03,weight_decay=0.))
    candidates=[]
    started=time.perf_counter()
    training_budget=None
    if wall_budget is not None:
        # Estimate gate overhead from six actual native validation forwards.
        # These baseline-only calls do not influence candidate construction.
        # Their cost counts against the budget too. Wall-clock matching is
        # approximate: an indivisible update or gate can overrun the reserve.
        gate_started=time.perf_counter()
        for c in bank[12:18]:
            backend.predict(c,target_name=name,candidate=base)
        gate_probe=time.perf_counter()-gate_started
        training_budget=max(0.,wall_budget-(time.perf_counter()-started)-6*gate_probe)
    train_started=time.perf_counter()
    next_mark=1
    try:
        with torch.no_grad():
            b.copy_(base)
        for i in range(steps):
            if training_budget is not None and time.perf_counter()-train_started>=training_budget:
                break
            c=bank[i%12]
            with torch.enable_grad():
                prediction=backend.driver.predict(backend.model,c.state,c.conditioning)
                loss=(prediction.float()-c.target.float()).square().mean()*c.loss_weight
                (grad,)=torch.autograd.grad(loss,b)
            b.grad=grad
            opt.step()
            opt.zero_grad(set_to_none=True)
            if training_budget is None:
                if i+1 in {steps//3,2*steps//3,steps}:
                    candidates.append((i+1,b.detach().cpu().clone()))
            else:
                elapsed=time.perf_counter()-train_started
                if elapsed >= training_budget*next_mark/3 or i+1==steps:
                    candidates.append((i+1,b.detach().cpu().clone()))
                    while next_mark<=3 and elapsed>=training_budget*next_mark/3:
                        next_mark+=1
        if training_budget is not None and not torch.equal(b.detach(),base):
            if not candidates or not torch.equal(candidates[-1][1],b.detach().cpu()):
                candidates.append((i+1,b.detach().cpu().clone()))
    finally:
        b.grad=None
        with torch.no_grad():
            b.copy_(old)
    return screen_candidates(base,candidates,bank[12:18],bank[18:24],backend.predictor(name),gate=GATE)


def test_activation_basis_bounded_orthonormal_and_no_hook_leak(internal_krea):
    backend,name,_,_=internal_krea
    b=backend.read_factor(name)
    bank=_cases(internal_krea,600,12)
    before={n:t.clone() for n,t in backend.model.state_dict().items()}
    basis=activation_directions(backend,name,b,bank,count=8)
    q=torch.stack([v.flatten() for v in basis],dim=1)
    torch.testing.assert_close(q.T@q,torch.eye(8,dtype=q.dtype),atol=1e-12,rtol=1e-12)
    with pytest.raises(MemoryError,match="budget"):
        activation_directions(backend,name,b,bank,count=8,max_stat_elements=1)
    assert not backend.network.wrapped[name]._forward_hooks
    assert all(torch.equal(t,before[n]) for n,t in backend.model.state_dict().items())


@pytest.mark.parametrize("model_fixture",["internal_krea","internal_anima"])
def test_paired_direction_and_conventional_ablation(request,model_fixture,monkeypatch):
    fixture=request.getfixturevalue(model_fixture)
    backend,name,_,_=fixture
    base=backend.read_factor(name)
    before={n:t.clone() for n,t in backend.model.state_dict().items()}
    orig=backend.driver.predict
    counts={"forward":0,"backward":0}
    def counted(*args,**kwargs):
        counts["forward"]+=1
        if torch.is_grad_enabled():
            counts["backward"]+=1
        return orig(*args,**kwargs)
    monkeypatch.setattr(backend.driver,"predict",counted)
    # Two independent source/noise/exploration seeds, same fixed model seed.
    for offset in (1000,2000):
        bank=_cases(fixture,offset,24)
        final=_cases(fixture,offset+100,12)
        broad=_cases(fixture,offset+200,12,lo=.2,hi=.8)
        init=_loss(backend,name,base,final)
        init_broad=_loss(backend,name,base,broad)
        time_budget=None
        for method in ("random_line","random_ls","activation_ls","muon_me","adamw","muon_me_timed"):
            counts.update(forward=0,backward=0)
            started=time.perf_counter()
            if method=="muon_me_timed":
                result=_baseline(backend,name,base,bank,steps=512,kind="muon_me",wall_budget=time_budget)
            elif method in ("muon_me","adamw"):
                # 68 updates * 3 forward equivalents = 204; 24 selection
                # plus 12 confirmation => max 240, equal random LS cap.
                result=_baseline(backend,name,base,bank,steps=68,kind=method)
            else:
                if method=="activation_ls":
                    # Eight directions plus 12 discovery capture forwards.
                    dirs=activation_directions(backend,name,base,bank[:12],count=8)
                else:
                    dirs=random_factor_directions(base,count=8,seed=offset+82)
                if method=="random_line":
                    result=random_line_cycle(base,dirs,bank[:12],bank[12:18],bank[18:],
                                              backend.predictor(name),radius=8.,gate=GATE)
                else:
                    result=solve_cycle(base,dirs,bank[:12],bank[12:18],bank[18:],
                                       backend.predictor(name),step=.25,damping=.001,radius=8.,gate=GATE)
            elapsed=time.perf_counter()-started
            if method=="random_ls":
                time_budget=elapsed
            fwd,bwd=counts["forward"],counts["backward"]
            after=_loss(backend,name,result.factor,final)
            after_broad=_loss(backend,name,result.factor,broad)
            report={"family":model_fixture,"seed":offset,"method":method,"accepted":result.accepted,
                    "initial":init,"loss":after,"broad_initial":init_broad,"broad_loss":after_broad,
                    "forward":fwd,"backward":bwd,"proxy":fwd+2*bwd,"seconds":elapsed,
                    "wall_budget":time_budget if method=="muon_me_timed" else None}
            print("LATENT_FORGE_ABLATION "+json.dumps(report,sort_keys=True))
            assert math.isfinite(after) and math.isfinite(after_broad)
            if method!="muon_me_timed":
                assert fwd+2*bwd <= (252 if method=="activation_ls" else 240)
            if method not in ("muon_me","adamw","muon_me_timed"):
                assert bwd==0
            elif method=="muon_me_timed":
                assert 0<=bwd<=512
            else:
                assert bwd==68
            assert all(torch.equal(t,before[n]) for n,t in backend.model.state_dict().items())
            assert all(p.grad is None for p in backend.model.parameters())
            if not result.accepted:
                assert torch.equal(result.factor,base)
