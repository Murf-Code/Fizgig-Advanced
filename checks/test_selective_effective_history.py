"""Bounded score-history replay: exact only under the stated input assumptions."""
import random
import pytest
from fizgig.training.selective_effective_history import LazyHistory
from fizgig.training.selective_effective_shadow import advance

def block(v): return {"score":v,"observability":1. if v is not None else None,"reason":None}

def test_repairs_history_residual_lazily():
    policy=LazyHistory(2,max_pending=4)
    refs={(1,0):block(.2),(1,1):block(.4),(2,0):block(-.2),(2,1):block(.4)}
    calls=[]
    def get(p,i):
        calls.append((p,i)); return refs[p,i]
    a=policy.step({0:block(.2+1e-13),1:block(.4)},get)
    assert not calls and a["pending_records"]==2
    b=policy.step({0:block(-.2),1:block(.4)},get)
    assert b["active"]==[1] and b["scores"][0]==0.
    assert calls==[(2,0),(1,0)]
    assert b["historical_reference_calls"]==1 and b["pending_records"]==2

@pytest.mark.parametrize("budget",[2,4,8])
def test_lazy_history_960_probes_with_ties_and_unknowns(budget):
    rng=random.Random(511)
    count=historical=peak=0
    for _ in range(80):
        policy=LazyHistory(28,max_pending=budget)
        refs={}
        ref_hist=[None]*28
        for p in range(1,13):
            if p%4==1:
                scores={i:rng.uniform(-1.,1.) for i in range(28)}
            elif p%4==2:
                scores={i:-(v or 0.) for i,v in enumerate(ref_hist)}
            elif p%4==3:
                scores={i:-.6 for i in range(28)}
            else:
                scores={i:(None if i%7==0 else rng.uniform(-1.,1.)) for i in range(28)}
            for i,v in scores.items(): refs[p,i]=block(v)
            cand={i:block(None if v is None else max(-1.,min(1.,v+rng.uniform(-1e-13,1e-13)))) for i,v in scores.items()}
            ref_hist,expected=advance(ref_hist,{i:v for i,v in scores.items() if v is not None},.5)
            result=policy.step(cand,lambda p,i:refs[p,i])
            assert result["active"]==expected
            assert all((a is None and b is None) or abs(a-b)<1e-9 for a,b in zip(ref_hist,result["scores"]))
            count+=len(result["reference_calls"]);historical+=result["historical_reference_calls"]
            peak=max(peak,len(result["pending_inputs"]))
    print(f"ASTRA_HISTORY_STRESS budget={budget} probes=960 reference_calls={count} historical={historical} peak_pending_blocks={peak}")
    assert peak<=28*(budget-1)
    assert 0<count<=960*28

def test_budget_expiry_and_unknown_retire_inputs():
    p=LazyHistory(2,max_pending=2)
    refs={(s,i):block(.25 if not(s==2 and i==1) else None) for s in (1,2) for i in range(2)}
    a=p.step({0:block(.25),1:block(.25)},lambda s,i:refs[s,i])
    assert len(a["pending_inputs"])==2
    b=p.step({0:block(.25),1:block(None)},lambda s,i:refs[s,i])
    assert b["pending_inputs"]==[] and b["budget_repairs"]==[0]
    assert set(b["reference_calls"])=={(1,0),(2,0),(2,1)}
