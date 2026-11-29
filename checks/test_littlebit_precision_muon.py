"""CPU math/checkpoint regression; CUDA out_dtype and swapping covered by precision_preflight."""
from pathlib import Path
import sys
import pytest
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
from precision_muon import lowp_backward,fp32_polynomial

class Lowp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,wd,wu,scale):
        xd=torch.nn.functional.linear(x,wd.to(x.dtype))
        out=torch.nn.functional.linear(xd,wu.to(x.dtype))*scale
        ctx.save_for_backward(x,xd,wd,wu)
        ctx.scale=scale
        return out
    backward=staticmethod(lowp_backward)

@pytest.mark.parametrize("shape",[(1,1,64),(2,11,64)])
def test_checkpoint_factor_contractions(shape):
    torch.manual_seed(123)
    x=torch.randn(shape,dtype=torch.bfloat16).requires_grad_()
    a=torch.randn(4,64).requires_grad_()
    b=torch.randn(128,4).requires_grad_()
    g=torch.randn((*shape[:-1],128),dtype=torch.bfloat16)
    y=checkpoint(lambda x,a,b:Lowp.apply(x,a,b,1.),x,a,b,use_reentrant=False)
    y.backward(g)
    h=torch.nn.functional.linear(x.detach(),a.detach().bfloat16())
    gx=g@b.detach().bfloat16()
    assert torch.equal(b.grad,g.reshape(-1,128).float().T@h.reshape(-1,4).float())
    assert torch.equal(a.grad,gx.reshape(-1,4).float().T@x.detach().reshape(-1,64).float())
    assert torch.equal(x.grad,gx@a.detach().bfloat16())

@pytest.mark.parametrize("shape",[(3,3072,4),(3,4,3072),(2,32,64)])
def test_fp32_matches_fp64(shape):
    torch.manual_seed(123)
    x=torch.randn(shape)
    coeff=(3.4445,-4.775,2.0315)
    y=fp32_polynomial(x,coeff,5,1e-7)
    z=x.double()
    tall=z.shape[-2]>z.shape[-1]
    if tall: z=z.transpose(-2,-1)
    z=z/z.norm(dim=(-2,-1),keepdim=True).clamp(min=1e-7)
    for _ in range(5):
        g=z@z.transpose(-2,-1)
        z=coeff[0]*z+(coeff[1]*g+coeff[2]*(g@g))@z
    if tall: z=z.transpose(-2,-1)
    assert float((y.double()-z).norm()/z.norm())<1e-4
