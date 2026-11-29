import torch
import pytest
from fizgig.training.backward_suite import dequant,RecomputeRMS,SwiProduct,GradientStash,lora_forward,passes
import torch.nn.functional as F

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_ops(dtype):
    torch.manual_seed(42)
    w=torch.randint(-127,128,(63,33),dtype=torch.int8); orig=w.clone(); s=torch.rand(63)
    assert torch.equal(dequant(w,s,dtype),w.to(dtype)*s.reshape(-1,1).to(dtype))
    assert torch.equal(w,orig)
    x=torch.randn(4,32,dtype=dtype).requires_grad_(); scale=torch.rand(32); g=torch.randn_like(x)
    a=F.rms_norm(x.float(),(32,),eps=1e-5,weight=scale.float()+1.).to(dtype); b=RecomputeRMS.apply(x,scale,1e-5)
    assert torch.equal(a,b); assert torch.equal(torch.autograd.grad(a,x,g)[0],torch.autograd.grad(b,x,g)[0])
    u=torch.randn_like(x).requires_grad_(); a=F.silu(x)*u; b=SwiProduct.apply(x,u)
    assert torch.equal(a,b); assert all(torch.equal(c,d) for c,d in zip(torch.autograd.grad(a,(x,u),g),torch.autograd.grad(b,(x,u),g)))
    class C:
        def save_for_backward(self,*args): self.saved=args
    wd=torch.randn(8,32);wu=torch.randn(32,8);c=C();a=F.linear(F.linear(x,wd.to(dtype)),wu.to(dtype))*.37
    assert torch.equal(a,lora_forward(c,x,wd,wu,.37))

def test_stash():
    p=torch.nn.Parameter(torch.randn(3,3));x=torch.randn(2,3);f=lambda:(x@p).square().sum()
    f().backward();ref=p.grad.clone();p.grad=None
    with GradientStash([p],True) as s: f().backward()
    assert s.evidence()['bytes']==36 and p.grad is None and torch.equal(s.read(p),ref)
    assert not s.handles and not s.saved
    with pytest.raises(RuntimeError):
        with GradientStash([p],True,cap=1): pass


def test_checkpoint_recompute():
    from torch.utils.checkpoint import checkpoint
    x=torch.randn(2,32,dtype=torch.bfloat16,requires_grad=True); u=torch.randn_like(x).requires_grad_(); scale=torch.rand(32)
    def f(x,u,optimized):
        r=RecomputeRMS.apply(x,scale,1e-5) if optimized else F.rms_norm(x.float(),(32,),eps=1e-5,weight=scale+1).to(x.dtype)
        return SwiProduct.apply(r,u) if optimized else F.silu(r)*u
    a=checkpoint(lambda x,u:f(x,u,False),x,u,use_reentrant=False); b=checkpoint(lambda x,u:f(x,u,True),x,u,use_reentrant=False)
    assert torch.equal(a,b)
    assert all(torch.equal(c,d) for c,d in zip(torch.autograd.grad(a.sum(),(x,u)),torch.autograd.grad(b.sum(),(x,u))))


def test_gate():
    import copy
    row=dict(state='z',output_matches_reference=True,input_sha256='i',factor_sha256='f',output_sha256='o',metrics={'m':{'reference':1.,'error':.01}})
    base=dict(status='finished',fixed_trials=[row]*4,memory_phase_peaks_bytes={p:[100*2**20,0] for p in ('forward','backward')})
    candidate=copy.deepcopy(base); candidate['memory_phase_peaks_bytes']['backward'][0]-=9*2**20
    assert passes(candidate,[base,base])[0]
    candidate['fixed_trials'][0]['metrics']['m']['error']=.03
    assert not passes(candidate,[base,base])[0]
    assert not passes(base,[base,base])[0]
