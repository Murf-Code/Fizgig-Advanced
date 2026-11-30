import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import native_codec as codec
import geometry_codec as geo
import qh_overlay_runtime as overlay
import q4_fast
import packed_wide as wide


@pytest.mark.parametrize("shape",[(128,128),(272,192),(528,256),(130,64)])
@pytest.mark.parametrize("name",["q4-had",overlay.NAME])
def test_decode_and_actions(shape,name):
    m,n=shape
    if name==overlay.NAME and m%16: pytest.skip("unaligned hybrid shape")
    torch.manual_seed(91)
    w=torch.randn(m,n).bfloat16()
    w[0]=0
    p,s=codec.encode(w,name) if name=="q4-had" else overlay.encode(w,codec._pack,codec._unpack)
    prepared=wide.state(p,s)
    if name=="q4-had":
        ref=torch.cat([geo._decode_tile(p,s,i,min(i+128,m),torch.bfloat16,codec._unpack) for i in range(0,m,128)])
    else:
        ref=overlay.rows(prepared,s,0,m)
    assert torch.equal(wide.decode(p,s,0,m,"torch",prepared),ref)
    for i in range(0,m,128):
        j=min(m,i+128)
        assert torch.equal(wide.decode(p,s,i,j,"torch",prepared),ref[i:j])
    x=torch.randn(2,7,n).bfloat16()
    dy=torch.randn(2,7,m).bfloat16()
    want=torch.nn.functional.linear(q4_fast.rotate(x),ref)
    want_dx=q4_fast.rotate((dy@ref).float()).bfloat16()
    assert torch.equal(wide.forward(x,p,s,192,"torch"),want)
    assert torch.equal(wide.backward(dy,p,s,192,"torch"),want_dx)
    budget=128*n*2/2**20
    assert wide.rows_for(s,budget)==min(m,128)
    for got,expected in ((wide.forward(x,p,s,budget,"torch"),want),(wide.backward(dy,p,s,budget,"torch"),want_dx)):
        assert torch.isfinite(got).all()
        assert (got.float()-expected.float()).norm()/expected.float().norm()<.015
    # Same storage pointer with different content must be decoded afresh.
    p2,s2=codec.encode(-w,name) if name=="q4-had" else overlay.encode(-w,codec._pack,codec._unpack)
    assert s==s2
    p.copy_(p2)
    assert torch.equal(wide.decode(p,s,0,m,"torch"),wide.decode(p2,s2,0,m,"torch"))
    if torch.cuda.is_available() and wide.triton is not None:
        pg=p.cuda()
        assert torch.equal(wide.decode(pg,s,0,m,"triton").cpu(),wide.decode(p,s,0,m,"torch"))
        for i in range(0,m,128):
            j=min(m,i+128)
            assert torch.equal(wide.decode(pg,s,i,j,"triton").cpu(),wide.decode(p,s,i,j,"torch"))
