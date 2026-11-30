"""Guarded QR-free displacement contraction versus the frozen reference."""
import math
import torch
from fizgig.training.selective_effective_score import pair_terms as ref, block_score
from fizgig.training.selective_effective_fast import pair_terms as fast


def test_fast_terms_and_scores():
    gen=torch.Generator().manual_seed(7)
    def rand(*shape): return torch.randn(shape,generator=gen,dtype=torch.float64)
    for i in range(400):
        r=3+(i%3); m=2*r+3; n=3*r+1
        a,b=rand(r,n),rand(m,r); g=rand(m,n)
        mode=i%10
        if mode==1: b.zero_()
        if mode==2: a.zero_()
        if mode==3: b[:,-1]=b[:,0]+b[:,1]
        if mode==4: a[-1]=a[0]+a[1]
        a0,b0=rand(r,n),rand(m,r)
        if mode==5: a0,b0=a.clone(),b.clone()
        if mode==6: a0,b0=a+1e-9*rand(r,n),b+1e-9*rand(m,r)
        if mode==7:
            R=rand(r,r)+5*torch.eye(r,dtype=a.dtype)
            a0,b0=torch.linalg.solve(R,a),b@R
        if mode==8: a0,b0=a+.01*rand(r,n),b+.01*rand(m,r)
        if mode==9:
            a0,b0=a+.01*rand(r,n),b+.01*rand(m,r); b[:,-1]*=1e-10
        s=.7; ga=s*b.T@g; gb=s*g@a.T
        if i%4==0: ga=ga.float().double(); gb=gb.float().double()
        if i%11==0: ga=ga*1.1
        p,q=ref(a,b,a0,b0,ga,gb,s),fast(a,b,a0,b0,ga,gb,s)
        assert p["compatible"]==q["compatible"]
        for key in ("dot","d2","z2","p2","consistency_error"):
            assert math.isclose(p[key],q[key],rel_tol=1e-7,abs_tol=1e-9),(i,key,p[key],q[key])
        assert (p["d2"]==0)==(q["d2"]==0)
        x,y=block_score([p]),block_score([q])
        assert x["reason"]==y["reason"]
        if x["score"] is not None:
            assert abs(x["score"]-y["score"])<1e-10
            assert (x["score"]>0)==(y["score"]>0)
        if x["observability"] is not None:
            assert abs(x["observability"]-y["observability"])<1e-8


def test_extreme_scale_falls_back_before_square():
    a=torch.tensor([[1e-80,0.]],dtype=torch.float64)
    b=torch.tensor([[1e-80],[0.]],dtype=torch.float64)
    a0=a*.5; b0=b*.5; g=torch.eye(2,dtype=torch.float64)
    s=1e160
    ga=s*(b.T@g); gb=s*(g@a.T)
    metrics={}
    p=ref(a,b,a0,b0,ga,gb,s)
    q=fast(a,b,a0,b0,ga,gb,s,metrics=metrics)
    assert q==p and metrics["fallbacks"]==1
