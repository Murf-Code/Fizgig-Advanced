"""CPU regression checks for aligned mixed-precision correction."""
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import qh_overlay_core as c
import qh_overlay_screen as s
import hadamard_scale_core as hs
import geometry_codec as geo


@pytest.mark.parametrize("seed",[0,1,2])
def test_isolated_scores(seed):
    torch.manual_seed(seed)
    z=torch.randn(32,128)
    x=torch.randn(23,128)
    g=torch.randn(23,32)
    d2=(z+.5*torch.randn_like(z)).bfloat16()
    d4=(z+.1*torch.randn_like(z)).bfloat16()
    fit=c.Fit(z,x,g,d2)
    initial=fit.metrics(d2)["objective"]
    ts=fit.tile_scores(d4)
    rs=fit.row_scores(d4)
    for i in range(2):
        for j in range(2):
            d=d2.clone()
            d[i*16:(i+1)*16,j*64:(j+1)*64]=d4[i*16:(i+1)*16,j*64:(j+1)*64]
            assert fit.metrics(d)["objective"]-initial==pytest.approx(float(ts[i,j]),abs=2e-7)
    for i in range(32):
        d=d2.clone()
        d[i]=d4[i]
        assert fit.metrics(d)["objective"]-initial==pytest.approx(float(rs[i]),abs=2e-7)


@pytest.mark.parametrize("m,n",[(1536,6144),(16384,6144)])
@pytest.mark.parametrize("cap",c.CAPS)
def test_real_byte_caps(m,n,cap):
    p=c.plans(m,n,cap,reserve=1024)
    assert p["tile_bytes"]<=p["mixed_bytes"]<=p["cap_bytes"]-1024
    assert p["mixed_bytes"]-p["tile_bytes"]<256


@pytest.mark.parametrize("bits",[3,4])
def test_packed_roundtrip(tmp_path,bits):
    torch.manual_seed(5)
    m,n=128,128
    z=torch.randn(m,n)
    c2,s2=hs.initial_codes(z,2)
    if bits==3:
        ch,sh=hs.initial_codes(z,3)
        mask=torch.arange(m)%2==0
        groups=mask[:,None].expand_as(s2)
        dh=hs.decode(ch,sh,3)
    else:
        ch,sh=geo.fitted_codes(z.reshape(m,n//64,64),4,False)
        ch=ch.reshape(m,n)
        mask=torch.arange(m//16*(n//64)).reshape(m//16,n//64)%2==0
        groups=c.groups(mask)
        dh=((ch.int()-7).reshape(m,n//64,64).bfloat16()*sh[...,None]).reshape(m,n)
    nb=(mask.numel()+7)//8+m*n//4+2*m*(n//64)+int(groups.sum())*64*(bits-2)//8
    decoded,archive=s.write_candidate(tmp_path,"toy","test",c2,s2,ch,sh,mask,bits,nb,"0"*64)
    expected=torch.where(groups.repeat_interleave(64,dim=1),dh,hs.decode(c2,s2,2))
    assert torch.equal(decoded,expected)
    assert archive["payload_bytes"]==nb
    assert archive["file_bytes"]>nb
