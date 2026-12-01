import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_format_refit as f
import native_codec as nc
import q4_execution as ex
import qh_overlay_runtime as ov
import geometry_codec as geo


@pytest.mark.parametrize("name",["q4","hybrid"])
def test_exact_control_and_fit(name):
    torch.manual_seed(6)
    w=torch.randn(128,128).bfloat16()
    if name=="q4":
        p,s=nc.encode(w,"q4-had")
        p,s=ex.repack(p,s),ex.execution_spec(s)
    else:
        p,s=ov.encode(w,nc._pack,nc._unpack)
    original=p.clone()
    q,sc,h=f.unpack_payload(p,s)
    assert torch.equal(f.pack_payload(p,s,q,sc,h),p)
    z=geo.hadamard(w.double())
    x=torch.randn(24,128,dtype=torch.float64)
    g=torch.randn(24,128,dtype=torch.float64)
    arms,diag=f.fit_projection(z,x,g,q,sc,h,maxiter=8,code_sweep=True)
    assert arms["scale_only"][2]["objective"] <= arms["control"][2]["objective"]
    assert arms["scale_code"][2]["objective"] <= arms["scale_only"][2]["objective"]+1e-9
    for a,b,_ in arms.values():
        new=f.pack_payload(p,s,a,b,h)
        assert new.nbytes==p.nbytes
        aa,bb,hh=f.unpack_payload(new,s)
        assert torch.equal(aa,a) and torch.equal(bb,b) and torch.equal(hh,h)
    assert torch.equal(p,original)
    assert torch.equal(arms["scale_only"][0],q)


def test_codebooks_and_zero_scale_leverage():
    q=torch.full((2,2,64),7,dtype=torch.uint8)
    h=torch.tensor([[True,False],[True,True]])
    q[0,1]=torch.arange(64)%4
    s=torch.ones((2,2),dtype=torch.bfloat16)
    assert f.decode(q,s,h)[0,64:68].tolist()==[-3.,-1.,1.,3.]
    assert torch.count_nonzero(f.decode(q,s,h)[1])==0
    z=torch.randn(2,128,dtype=torch.float64)
    x=torch.randn(8,128,dtype=torch.float64)
    g=torch.randn(8,2,dtype=torch.float64)
    arms,_=f.fit_projection(z,x,g,q,s,h,maxiter=5)
    assert torch.equal(arms["scale_only"][1][1],s[1])
    bad=q.clone(); bad[1,0,0]=15
    with pytest.raises(ValueError): f.check(bad,s,h)
    bad=q.clone(); bad[0,1,0]=4
    with pytest.raises(ValueError): f.check(bad,s,h)
    bad=q.clone(); bad[1,0,0]=14
    s[1,0]=torch.finfo(torch.bfloat16).max
    with pytest.raises(ValueError): f.check(bad,s,h)


def test_strata_normalization():
    torch.manual_seed(5)
    z=torch.randn(4,64,dtype=torch.float64)
    panels=[(t,i,torch.randn(3,64),torch.randn(3,4))
            for t in (0,1) for i in ("a","b")]
    x,g=f.normalized_panels(z,panels)
    assert (x@z.T).square().sum().item()==pytest.approx(2.)
    assert (g@z).square().sum().item()==pytest.approx(2.)
    with pytest.raises(ValueError): f.normalized_panels(z,panels[:-1])
