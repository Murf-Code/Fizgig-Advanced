"""CPU regression checks for fixed-budget LB2 continuation."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import lb2_continue_core as c
import lb2_budget_sweep as s
import binary_qat_screen as e
import binary_qat_objective as h


def fixture():
    torch.manual_seed(42)
    m,n,r=19,31,5
    cs=[]
    for _ in range(2):
        a=torch.where(torch.randn(r,n)>=0,1.,-1.).bfloat16()
        b=torch.where(torch.randn(m,r)>=0,1.,-1.).bfloat16()
        cs.append((a,b,torch.randn(m).bfloat16(),torch.randn(n).bfloat16(),torch.randn(r).bfloat16()))
    w=torch.randn(m,n).bfloat16()
    x,g=torch.randn(7,n),torch.randn(7,m)
    return w,[(x,g,x@w.float().T,g@w.float())],cs


def test_pooled_fit_dense_oracle():
    w,fit,cs=fixture()
    x,g,y,dx=fit[0]
    wh=sum(((b.float()*l.float())@a.float())*row.float()[:,None]*col.float()[None,:]
           for a,b,row,col,l in cs)
    expected=[float((a-b).square().sum()/b.square().sum())
              for a,b in ((wh,w.float()),(x@wh.T,y),(g@wh,dx))]
    actual=c.fit_metrics(w,fit,cs)
    assert actual["objective"]==pytest.approx(sum(a*b for a,b in zip(c.WEIGHTS,expected)),rel=1e-6)
    for k,v in zip(("weight_rms","forward_rms","dx_rms"),expected):
        assert actual[k]**2==pytest.approx(v,rel=1e-6)


def test_restart_exact_hard_components():
    w,fit,cs=fixture()
    paths=torch.nn.ModuleList([s.PackedRestart(t) for t in cs])
    c.reset_shadows(paths)
    actual,nb=e.packed(paths,*w.shape)
    assert c.sign_counts(cs,actual)==[0]*4
    assert all(torch.equal(a,b) for old,new in zip(cs,actual) for a,b in zip(old,new))
    assert all(torch.all(p.a.abs()==c.SHADOW) and torch.all(p.b.abs()==c.SHADOW) for p in paths)


def test_guard_and_checkpoint_schedule():
    hist=[{"step":step,"net_sign_changes":[0]*4,"cumulative_flips_per_element":[0.]*4,
           "development":{"objective":1.}} for step in c.CHECKPOINTS]
    assert not c.validate_history(hist,"scale-only")
    assert not c.validate_history(hist,"sign-enabled")
    hist[-1]["net_sign_changes"][0]=1
    hist[-1]["cumulative_flips_per_element"][0]=.1
    assert c.validate_history(hist,"sign-enabled")
    with pytest.raises(ValueError,match="fixed signs"):
        c.validate_history(hist,"scale-only")
    with pytest.raises(ValueError,match="incomplete"):
        c.validate_history(hist[:-1],"sign-enabled")


def test_optimizer_sign_enabled_toy():
    # Deliberately incompatible all-positive signs and negative teacher.
    # Exercise the real optimizer, not a claim of convergence on Krea2.
    m,n,r=8,8,2
    cs=[(torch.ones(r,n).bfloat16(),torch.ones(m,r).bfloat16(),
         torch.ones(m).bfloat16(),torch.ones(n).bfloat16(),
         torch.full((r,),.25).bfloat16()) for _ in range(2)]
    w=-torch.ones(m,n).bfloat16()
    x,g=torch.ones(2,n),torch.ones(2,m)
    fit=[(x,g,x@w.float().T,g@w.float())]
    histories={}
    for arm,lr in c.ARMS.items():
        paths=torch.nn.ModuleList([s.PackedRestart(t) for t in cs])
        c.reset_shadows(paths)
        hist=[]
        def record(ps,stats):
            current,_=e.packed(ps,m,n)
            hist.append({**stats,"net_sign_changes":c.sign_counts(cs,current),
                         "development":{"objective":c.fit_metrics(w,fit,current)["objective"]}})
        record(paths,{"step":0,"cumulative_flips_per_element":[0.]*4})
        h.optimize(paths,w,fit,lr,warmup=c.WARMUP,steps=c.STEPS,
                   callback=record,seed=c.SEED,weights=c.WEIGHTS)
        assert c.validate_history(hist,arm)==(arm=="sign-enabled")
        histories[arm]=hist
    for i in (0,1):
        assert histories["scale-only"][i]["development"]==histories["sign-enabled"][i]["development"]
