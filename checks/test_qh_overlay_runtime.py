"""Exact packed overlay roundtrip and bounded first-order action checks."""
import sys
from pathlib import Path
import torch
import pytest
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import native_codec as codec
import qh_overlay_runtime as o
import qh_overlay_core as core
import geometry_codec as geo
import hadamard_scale_core as hs
import q4_fast


@pytest.mark.parametrize("m,n",[(128,128),(272,192),(528,256)])
def test_weight_only_roundtrip(m,n):
    torch.manual_seed(21)
    w=torch.randn(m,n).bfloat16()
    w[0]=0
    p,s=o.encode(w,codec._pack,codec._unpack)
    q2,q4,scales,mask=o.parts(p,s)
    z=geo.hadamard(w.float())
    c2,s2=hs.initial_codes(z,2,tile=8192)
    c4,s4=geo.fitted_codes(z.reshape(m,n//64,64),4,False)
    d2=hs.decode(c2,s2,2)
    d4=((c4.bfloat16()-7)*s4[...,None]).reshape(m,n)
    priority=((d4.float()-z).square()-(d2.float()-z).square()).reshape(-1,16,n//64,64).sum((1,3))
    selected=core.select(priority,s["high_tiles"])
    assert torch.equal(o.mask_bits(mask,m,n,codec._unpack),selected)
    expected=torch.where(core.groups(selected).repeat_interleave(64,dim=1),d4,d2)
    state=o.prepare(p,s,codec._unpack)
    decoded=torch.cat([o.rows(state,s,i,min(i+128,m)) for i in range(0,m,128)])
    assert torch.equal(decoded,expected)
    assert p.nbytes==sum(o.lengths(s))<=m*n*3//8
    with pytest.raises(ValueError):
        o.validate(p[:-1],s,codec._unpack)
    bad=p.clone(); bad[-1]^=1
    with pytest.raises(ValueError):
        o.validate(bad,s,codec._unpack)
    bad=p.clone(); bad[q2.nbytes:q2.nbytes+4]=255
    with pytest.raises(ValueError):
        o.validate(bad,s,codec._unpack)


@pytest.mark.parametrize("name",["q4","hybrid"])
def test_frozen_actions_and_recompute(name):
    torch.manual_seed(8)
    w=torch.randn(528,256).bfloat16()
    if name=="hybrid":
        p,s=o.encode(w,codec._pack,codec._unpack)
        layer=torch.nn.Linear(256,528,bias=False,device="meta")
        o.install(layer,p,s)
        ref=o.prepare(p,s,codec._unpack)
        rows=256
        get=lambda i,j:o.rows(ref,s,i,j)
    else:
        p,s=codec.encode(w,"q4-had")
        layer=torch.nn.Linear(256,528,bias=False,device="meta")
        q4_fast.install_fast(layer,p,s,"blocks.0.mlp.up.weight")
        import grouped_q6
        rows=512
        get=lambda i,j:grouped_q6.decode(p,s,i,j,torch.bfloat16,True)
    x=torch.randn(2,3,256).bfloat16().requires_grad_()
    dy=torch.randn(2,3,528).bfloat16()
    z=q4_fast.rotate(x.detach())
    want=torch.cat([torch.nn.functional.linear(z,get(i,min(i+rows,528))) for i in range(0,528,rows)],-1)
    dx=torch.zeros_like(x,dtype=torch.float32)
    for i in range(0,528,rows):
        j=min(i+rows,528)
        dx.add_((dy[...,i:j]@get(i,j)).float())
    want_dx=q4_fast.rotate(dx).bfloat16()
    y=layer(x)
    assert torch.equal(y,want)
    assert torch.equal(torch.autograd.grad(y,x,dy)[0],want_dx)
    from fizgig.families.lora import LoRALinear,TRAINABLE
    mod=LoRALinear(layer)
    mod.add(TRAINABLE,rank=4,alpha=4,trainable=True)
    ps=[x,*mod.adapters.parameters()]
    y=mod(x)
    g=torch.autograd.grad(y,ps,dy)
    replay=checkpoint(mod,x,use_reentrant=False)
    rg=torch.autograd.grad(replay,ps,dy)
    assert torch.equal(y,replay)
    assert all(torch.equal(a,b) and torch.isfinite(a).all() for a,b in zip(g,rg))
    assert layer.weight.grad is None and layer.weight.dtype==torch.uint8
    # Ring slot is overwritten only after each local backward completes.
    before=layer.weight.detach().clone()
    layer.weight.data.copy_(torch.zeros_like(before))
    layer.weight.data.copy_(before)
    assert torch.equal(layer(x),want)
