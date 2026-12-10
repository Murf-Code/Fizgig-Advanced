"""Validation scheduling: exact gate equivalence with a bounded one-case cache."""
from types import SimpleNamespace
import json
import time

import pytest
import torch

from fizgig.training.latent_forge.controller import screen_candidates, solve_cycle
from fizgig.training.latent_forge.solvers import random_factor_directions
from fizgig.training.lora_edit import LossGate
from test_latent_forge_prefix import late
from test_latent_forge_internal import internal_anima, _cases
from test_anima_background_thinning import tiny


def _case(source, target, weight=1.):
    return SimpleNamespace(source_id=source,target=torch.tensor([target],dtype=torch.float32),loss_weight=weight)


def test_source_major_scores_order_noops_ties_and_budget():
    base=torch.zeros(1)
    selection=[_case("s1",2.,.5),_case("s2",3.,2.)]
    confirmation=[_case("c1",2.),_case("c2",3.)]
    # Deliberately reuse the same generator buffer.
    def candidates():
        buf=torch.zeros_like(base)
        for label,value in [("noop",0.),("first",1.),("tie",1.),("worse",-1.),("last",.5)]:
            buf.fill_(value)
            yield label,buf
    def run(source_major,budget):
        visits=[]
        def predict(factor,case):
            visits.append((case.source_id,float(factor.item())))
            assert not torch.is_grad_enabled()
            return factor
        r=screen_candidates(base,candidates(),selection,confirmation,predict,
                            source_major=source_major,max_candidate_bytes=budget)
        return r,visits
    old,old_visits=run(False,64)
    for budget in (0,4,8,64):
        new,visits=run(True,budget)
        assert new.accepted and torch.equal(new.factor,old.factor)
        assert new.selection==old.selection and new.confirmation==old.confirmation
        assert sorted(visits)==sorted(old_visits)
        assert new.selection[0]=={"fraction":"noop","skipped":"native no-op"}
        assert new.selection[1]["relative_gain"]==new.selection[2]["relative_gain"]
        assert len([x for x in visits if x[0].startswith("c")])==4
        if budget==64:
            assert [x[0] for x in visits[:10]]==["s1"]*5+["s2"]*5
            assert visits[-4:]==[("c1",0.),("c1",1.),("c2",0.),("c2",1.)]
        if budget==0:
            assert visits==old_visits


def test_source_major_never_tries_runner_up_after_confirmation_rejects():
    base=torch.zeros(1)
    selection=[_case("s",2.)]
    confirmation=[_case("c",-.1)]
    visited=[]
    def predict(factor,case):
        visited.append((case.source_id,float(factor.item())))
        return factor
    r=screen_candidates(base,[(1,torch.tensor([2.])),(2,torch.tensor([1.]))],
                        selection,confirmation,predict,source_major=True)
    assert not r.accepted and torch.equal(r.factor,base)
    assert visited[-2:]==[("c",0.),("c",2.)]
    assert r.confirmation is not None and not r.confirmation["passed"]


def test_source_major_all_noops_and_empty_candidates():
    base=torch.zeros(1)
    s=[_case("s",1.)]
    c=[_case("c",1.)]
    for candidates in ([],[(0,base.clone())]):
        visits=[]
        def predict(factor,case):
            visits.append(case.source_id)
            return factor
        r=screen_candidates(base,candidates,s,c,predict,source_major=True)
        assert not r.accepted and r.confirmation is None
        assert visits==["s"]


@pytest.mark.parametrize("family_fixture",["late","internal_anima"])
def test_validation_prefix_reuse_exact_cycle_and_block_counts(request,family_fixture):
    fixture=request.getfixturevalue(family_fixture)
    b,name,_,_=fixture
    base=b.read_factor(name)
    bank=_cases(fixture,6200,24)
    ds=random_factor_directions(base,count=8,seed=82)
    snapshot={n:t.clone() for n,t in b.model.state_dict().items()}
    counts=[0]*len(b.model.blocks)
    def hook(i):
        def observe(*args):
            counts[i]+=1
        return observe
    handles=[block.register_forward_hook(hook(i)) for i,block in enumerate(b.model.blocks)]
    def run(source_major):
        counts[:]=[0]*len(counts)
        start=time.perf_counter()
        with b.prefix_predictor(name,validation_source_major=source_major) as p:
            r=solve_cycle(base,ds,bank[:4],bank[12:18],bank[18:24],p,
                          scheme="one_sided",step=.25,damping=.001,radius=8.,
                          gate=LossGate(.002,.10))
            stats=dict(hits=p.hits,captures=p.captures,cache_bytes=p.peak_retained_bytes,
                       boundary=p.boundary,blocks=sum(counts))
        assert p.retained_bytes==0
        stats["seconds"]=time.perf_counter()-start
        return r,stats,list(counts)
    try:
        old,a,normal=run(False)
        new,z,reused=run(True)
    finally:
        for h in handles:h.remove()
    assert new.accepted==old.accepted
    assert torch.equal(new.factor,old.factor)
    assert new.selection==old.selection and new.confirmation==old.confirmation
    extra=sum("skipped" not in x for x in new.selection)*6
    if new.confirmation is not None:
        extra+=6
    assert z["hits"]-a["hits"]==extra
    assert a["captures"]-z["captures"]==extra
    assert a["cache_bytes"]==z["cache_bytes"]
    boundary=z["boundary"]
    assert all(reused[i]==normal[i]-extra for i in range(boundary))
    assert reused[boundary:]==normal[boundary:]
    assert all(torch.equal(t,snapshot[n]) for n,t in b.model.state_dict().items())
    assert all(p.grad is None for p in b.model.parameters())
    print("LATENT_FORGE_VALIDATION_PREFIX "+json.dumps(dict(family=family_fixture,
          accepted=new.accepted,old=a,new=z,additional_hits=extra),sort_keys=True))
