import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import native_codec as codec
import q4_execution as ex
import packed_wide as wide


@pytest.mark.parametrize("shape",[(128,64),(130,192),(528,256)])
def test_lossless_repack_and_actions(shape):
    m,n=shape
    torch.manual_seed(42)
    w=torch.randn(m,n).bfloat16()
    w[0]=0
    p,s=codec.encode(w,"q4-had")
    q=ex.repack(p,s)
    assert q.nbytes==p.nbytes
    assert torch.equal(ex.restore(q,ex.execution_spec(s)),p)
    assert torch.equal(ex.decode(q,ex.execution_spec(s),0,m),wide.decode(p,s,0,m,"torch"))
    x=torch.randn(2,7,n).bfloat16()
    dy=torch.randn(2,7,m).bfloat16()
    assert torch.equal(ex.action(x,q,ex.execution_spec(s),backend="torch"),wide.forward(x,p,s,192,"torch"))
    assert torch.equal(ex.action(dy,q,ex.execution_spec(s),back=True,backend="torch"),wide.backward(dy,p,s,192,"torch"))
    if torch.cuda.is_available() and ex.triton is not None:
        for a,back in ((x,False),(dy,True)):
            a=a.cuda()
            got=ex.action(a,q.cuda(),ex.execution_spec(s),back=back)
            expected=ex.action(a,q.cuda(),ex.execution_spec(s),back=back,backend="torch")
            assert torch.isfinite(got).all()
            assert (got.float()-expected.float()).norm()/expected.float().norm()<.015


def test_all_codes_and_scale_bits():
    m,n=130,64
    s={"codec":"q4-had","shape":[m,n],"group":64}
    values=torch.arange(m*n,dtype=torch.int32).reshape(m,n)%15
    scales=torch.linspace(0,3,m).bfloat16()
    p=torch.cat([torch.cat((codec._pack(values[i:i+128],4),scales[i:i+128].view(torch.uint8))) for i in range(0,m,128)])
    q=ex.repack(p,s)
    assert torch.equal(ex.restore(q,ex.execution_spec(s)),p)
    assert torch.equal(ex.decode(q,ex.execution_spec(s),0,m),(values.bfloat16()-7)*scales[:,None])
    with pytest.raises(ValueError): ex.parts(q[:-1],ex.execution_spec(s))


@pytest.mark.parametrize("code,scale",[(15,1.),(7,float("nan")),(7,float("inf")),(7,-1.)])
def test_reject_bad_payload(code,scale):
    s={"codec":"q4-had","shape":[1,64],"group":64}
    p=torch.cat((codec._pack(torch.full((64,),code,dtype=torch.uint8),4),torch.tensor([scale],dtype=torch.bfloat16).view(torch.uint8)))
    with pytest.raises(ValueError): ex.repack(p,s)


def test_distinct_codec():
    p,s=codec.encode(torch.ones(128,64,dtype=torch.bfloat16),"q4-had")
    q=ex.repack(p,s)
    with pytest.raises(ValueError): ex.parts(q,s)
    with pytest.raises(ValueError): codec.validate(q,ex.execution_spec(s))
