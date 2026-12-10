"""Test cheaper residual response estimation, retaining independent validation."""
import json
import math
import time

import pytest
import torch

from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.latent_forge.directions import activation_directions
from fizgig.training.latent_forge.solvers import directional_response, random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_internal import internal_krea, internal_anima, _cases, _loss
from test_anima_background_thinning import tiny
from test_latent_forge_ablation import _baseline


@pytest.mark.parametrize("sign",[-1,1])
def test_one_sided_exact_linear_response_and_call_count(sign):
    b=torch.zeros(3,2,dtype=torch.float64)
    x=torch.arange(12,dtype=torch.float64).reshape(6,2)/10
    ds=random_factor_directions(b,count=4,seed=1)
    calls=[]
    def predict(factor):
        calls.append(1)
        return x@factor.T
    p,j=directional_response(predict,b,ds,step=.25,scheme="one_sided",sign=sign)
    assert len(calls)==5
    expected=torch.stack([(x@d.T).flatten() for d in ds],dim=1)
    torch.testing.assert_close(j,expected,atol=1e-12,rtol=1e-12)
    assert torch.count_nonzero(p)==0
    with pytest.raises(ValueError,match="rounded away"):
        directional_response(lambda f:f,torch.ones(1,dtype=torch.bfloat16),[torch.ones(1)],
                             step=1e-8,scheme="one_sided",sign=sign)


@pytest.mark.parametrize("model_fixture",["internal_krea","internal_anima"])
def test_cheaper_response_ablation(request,model_fixture,monkeypatch):
    fixture=request.getfixturevalue(model_fixture)
    backend,name,_,_=fixture
    base=backend.read_factor(name)
    snapshot={n:p.clone() for n,p in backend.model.state_dict().items()}
    raw_predict=backend.driver.predict
    counts={"f":0,"b":0}
    def counted(*args,**kwargs):
        counts["f"]+=1
        counts["b"]+=int(torch.is_grad_enabled())
        return raw_predict(*args,**kwargs)
    monkeypatch.setattr(backend.driver,"predict",counted)
    # Fresh source/noise seeds, paired arms; not reused from Step 7.
    for seed in (3000,4000):
        bank=_cases(fixture,seed,24)
        final=_cases(fixture,seed+100,12)
        broad=_cases(fixture,seed+200,12,lo=.2,hi=.8)
        initial=_loss(backend,name,base,final)
        broad_initial=_loss(backend,name,base,broad)
        for method,scheme,n,cap in (
            ("central12","central",12,240),
            ("one12","one_sided",12,144),
            ("one4","one_sided",4,72),
            ("activation_one4","one_sided",4,76),
            ("adamw12",None,0,72),
        ):
            counts.update(f=0,b=0)
            start=time.perf_counter()
            if method=="adamw12":
                # 12 train forwards + 12 backward*2 + <=36 gate forwards.
                result=_baseline(backend,name,base,bank,steps=12,kind="adamw")
            else:
                if method=="activation_one4":
                    dirs=activation_directions(backend,name,base,bank[:n],count=8)
                else:
                    dirs=random_factor_directions(base,count=8,seed=seed+82)
                result=solve_cycle(base,dirs,bank[:n],bank[12:18],bank[18:24],
                                   backend.predictor(name),step=.25,damping=.001,radius=8.,
                                   scheme=scheme,gate=LossGate(.002,.10))
            elapsed=time.perf_counter()-start
            f,b=counts["f"],counts["b"]
            assert f+2*b<=cap
            assert b==(12 if method=="adamw12" else 0)
            after=_loss(backend,name,result.factor,final)
            after_broad=_loss(backend,name,result.factor,broad)
            print("LATENT_FORGE_SPEED "+json.dumps(dict(family=model_fixture,seed=seed,
                 method=method,accepted=result.accepted,initial=initial,loss=after,
                 broad_initial=broad_initial,broad_loss=after_broad,forward=f,backward=b,
                 proxy=f+2*b,seconds=elapsed),sort_keys=True))
            assert math.isfinite(after) and math.isfinite(after_broad)
            if not result.accepted:
                assert torch.equal(result.factor,base)
            assert all(torch.equal(p,snapshot[n]) for n,p in backend.model.state_dict().items())
            assert all(p.grad is None for p in backend.model.parameters())
