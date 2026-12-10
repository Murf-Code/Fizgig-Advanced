"""Adaptive directions and exact resume/export qualification."""
import json
import math
from dataclasses import replace

import pytest
import torch
from safetensors.torch import load_file

from fizgig.training.latent_forge.adaptive import adaptive_directions
from fizgig.training.latent_forge.session import ForgeSession,SessionConfig
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.families.lorafile import family_keys
from test_latent_forge_both_factors import _controlled
from test_latent_forge_prefix import late
from test_latent_forge_internal import _cases


def test_adaptive_basis_budget_mask_history_rng():
    base=torch.zeros(12)
    history=[torch.eye(12)[0],torch.eye(12)[0],torch.eye(12)[1]]
    mask=torch.ones(12,dtype=torch.bool)
    mask[0]=False
    rng=torch.get_rng_state().clone()
    ds=adaptive_directions(base,history,count=4,seed=3,reuse=2,active_mask=mask)
    q=torch.stack(ds,dim=1)
    torch.testing.assert_close(q.T@q,torch.eye(4,dtype=torch.float64),rtol=1e-12,atol=1e-12)
    assert torch.equal(q[:,0],torch.eye(12,dtype=torch.float64)[1])
    assert torch.count_nonzero(q[0])==0 and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(x,y) for x,y in zip(ds,adaptive_directions(base,history,count=4,seed=3,reuse=2,active_mask=mask)))
    with pytest.raises(MemoryError,match="budget"):
        adaptive_directions(base,history,count=4,max_basis_elements=47)


def _fresh(bank,offset):
    return [replace(c,source_id=f"{offset}-{c.source_id}") for c in bank]


def test_session_exact_resume_source_ledger_and_rejection(tmp_path):
    b,bank=_controlled()
    group=FactorGroup.both(b,["0"])
    cfg=SessionConfig(directions=3,reuse=1,step=.01,radius=4.,min_gain=.0001,max_regression=.1)
    session=ForgeSession(b,group,identity="controlled-v1",config=cfg)
    result=session.advance(bank[:4],bank[4:6],bank[6:])
    assert result.accepted and session.accepted==1
    path=tmp_path/"resume.safetensors"
    session.save(path)
    resumed=ForgeSession.load(path,b,group,identity="controlled-v1")
    assert torch.equal(resumed.factor,session.factor)
    assert all(torch.equal(x,y) for x,y in zip(resumed.history,session.history))
    with pytest.raises(ValueError,match="identity"):
        ForgeSession.load(path,b,group,identity="wrong-base")
    with pytest.raises(ValueError,match="fresh"):
        resumed.advance(bank[:4],bank[4:6],bank[6:])
    fresh=_fresh(bank,1)
    # Exact same continuation, with new sources and native target values.
    x=session.advance(fresh[:4],fresh[4:6],fresh[6:])
    y=resumed.advance(fresh[:4],fresh[4:6],fresh[6:])
    assert torch.equal(x.factor,y.factor) and x.selection==y.selection and x.confirmation==y.confirmation
    assert session.used==resumed.used and session.cycle==resumed.cycle==2
    # Already perfect target => rejection and unchanged state; consume sources.
    perfect=[replace(c,target=group.predictor(b)(resumed.factor,c)) for c in _fresh(bank,2)]
    before=resumed.factor.clone()
    count=resumed.accepted
    r=resumed.advance(perfect[:4],perfect[4:6],perfect[6:])
    assert not r.accepted and torch.equal(resumed.factor,before) and resumed.accepted==count
    assert resumed.cycle==3
    resumed.save(path)
    again=ForgeSession.load(path,b,group,identity="controlled-v1")
    assert torch.equal(again.factor,before) and again.used==resumed.used
    assert torch.equal(group.pack(b),session.original)


def test_native_export_and_adaptive_comparison(late,tmp_path):
    b,name,_,_=late
    group=FactorGroup.both(b,[name])
    cfg=SessionConfig(directions=8,reuse=3)
    adaptive=ForgeSession(b,group,identity="mini-krea",config=cfg)
    random=ForgeSession(b,group,identity="mini-krea",config=replace(cfg,reuse=0))
    final=_cases(late,15000,12)
    def score(session):
        p=group.predictor(b)
        return sum(float((p(session.factor,c).double()-c.target.double()).square().mean()) for c in final)/len(final)
    initial=score(adaptive)
    for seed in (12000,12100,12200):
        bank=_cases(late,seed,24)
        for arm in (adaptive,random):
            arm.advance(bank[:4],bank[12:18],bank[18:])
    assert math.isfinite(score(adaptive)) and math.isfinite(score(random))
    print("LATENT_FORGE_ADAPTIVE "+json.dumps(dict(initial=initial,adaptive=score(adaptive),random=score(random),
          adaptive_accepted=adaptive.accepted,random_accepted=random.accepted),sort_keys=True))
    path=tmp_path/"export.safetensors"
    adaptive.export(path)
    sd=load_file(path)
    ka,kb,kal=family_keys(b.driver.description,name)
    edits=group.unpack(adaptive.factor)
    assert torch.equal(sd[ka],edits[(name,"A")])
    assert torch.equal(sd[kb],edits[name])
    assert sd[kal].item()==2.
    ck=tmp_path/"checkpoint.safetensors"
    adaptive.save(ck)
    restored=ForgeSession.load(ck,b,group,identity="mini-krea")
    assert torch.equal(restored.factor,adaptive.factor)
    assert torch.equal(group.pack(b),adaptive.original)
