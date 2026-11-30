"""CPU exact-term screen: no tolerance is accepted for this candidate."""
import math
import struct
import torch
import pytest
from fizgig.training.selective_effective_score import pair_terms as reference, block_score
from fizgig.training.selective_effective_exact import pair_terms as exact
from fizgig.training.selective_effective_shadow import advance

def fixture(gen,m,n,r,mode,dtype=torch.float64):
    def rand(*shape): return torch.randn(shape,generator=gen,dtype=dtype)
    a,b=rand(r,n),rand(m,r)
    a0,b0=a+.01*rand(r,n),b+.01*rand(m,r)
    if mode==1: b.zero_()
    if mode==2: a.zero_()
    if mode==3: b[:,-1]=b[:,0]
    if mode==4: a[-1]=a[0]
    if mode==5: a0,b0=a.clone(),b.clone()
    if mode==6: a0,b0=a+1e-8*rand(r,n),b+1e-8*rand(m,r)
    if mode==7: a0,b0=a*2,b*.5
    if mode==8: b[:,-1]*=1e-10
    if mode==9: a*=1e-6; b*=1e6; a0*=1e-6; b0*=1e6
    # Thin-product G = X Y^T avoids a dense m*n gradient allocation.
    x,y=rand(m,3),rand(n,3)
    scale=.7
    ga=scale*((b.T@x)@y.T); gb=scale*(x@(y.T@a.T))
    if mode==10: ga*=1.1
    if mode==11: ga.zero_(); gb.zero_()
    return a,b,a0,b0,ga,gb,scale

def bits(v):
    if isinstance(v,float): return struct.pack("!d",v)
    if isinstance(v,dict): return {k:bits(x) for k,x in v.items()}
    return v

@pytest.mark.parametrize("threads",[1,2])
def test_reference_order_exact_terms(threads):
    old=torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        g=torch.Generator().manual_seed(321)
        for i in range(384):
            r=2+i%7
            args=fixture(g,3*r+1,2*r+3,r,i%12,torch.float32 if i%2 else torch.float64)
            assert bits(reference(*args))==bits(exact(*args)),i
    finally:
        torch.set_num_threads(old)

def test_reference_order_exact_blocks_and_history():
    gen=torch.Generator().manual_seed(83)
    old_ref=old_exact=[None]*28
    for probe in range(12):
        rs,es={},{}
        for i in range(28):
            pairs=[fixture(gen,13,15,3,(i+probe+j)%12) for j in range(3)]
            a=block_score([reference(*p) for p in pairs])
            b=block_score([exact(*p) for p in pairs])
            assert bits(a)==bits(b)
            if a["score"] is not None:
                rs[i]=a["score"]
                es[i]=b["score"]
        old_ref,rm=advance(old_ref,rs,.5)
        old_exact,em=advance(old_exact,es,.5)
        assert bits(dict(enumerate(old_ref)))==bits(dict(enumerate(old_exact)))
        assert rm==em
