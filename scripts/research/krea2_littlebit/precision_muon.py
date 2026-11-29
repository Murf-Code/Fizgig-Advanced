"""Opt-in worker-local precision experiment. Keep BF16 forward and input VJP.
No changes to native optimizer momentum, decay, LR or polynomial coefficients.
"""
from contextlib import contextmanager
import torch


def factor_mm(a,b):
    with torch.autocast(a.device.type,enabled=False):
        if a.is_cuda and a.dtype==b.dtype and a.dtype in (torch.bfloat16,torch.float16):
            return torch.mm(a,b,out_dtype=torch.float32)
        return a.float()@b.float()


def lowp_backward(ctx,g):
    x,xd,wd,wu=ctx.saved_tensors
    if wd.dtype!=torch.float32 or wu.dtype!=torch.float32:
        raise RuntimeError("precision experiment requires FP32 LoRA master factors")
    g=g.to(x.dtype)*ctx.scale
    gxd=g@wu.to(x.dtype)
    g2,xd2,gxd2,x2=(a.reshape(-1,a.shape[-1]) for a in (g,xd,gxd,x))
    return gxd@wd.to(x.dtype),factor_mm(gxd2.T,x2),factor_mm(g2.T,xd2),None


def fp32_polynomial(x,coeff,steps,eps):
    # Chunk only independent matrices. Avoid converting a full shape batch
    # and all its intermediate temporaries to FP32 simultaneously.
    a,b,c=coeff
    tall=x.size(-2)>x.size(-1)
    out=torch.empty_like(x,dtype=torch.float32)
    chunk=max(1,(16*1024**2)//(4*x.shape[-1]*x.shape[-2]))
    with torch.autocast(x.device.type,enabled=False):
        for i in range(0,len(x),chunk):
            y=x[i:i+chunk].float()
            if tall: y=y.transpose(-2,-1)
            y=y/y.norm(dim=(-2,-1),keepdim=True).clamp(min=eps)
            for _ in range(steps):
                gram=y@y.transpose(-2,-1)
                upd=torch.baddbmm(gram,gram,gram,beta=b,alpha=c)
                y=torch.baddbmm(y,upd,y,beta=a)
            out[i:i+chunk].copy_(y.transpose(-2,-1) if tall else y)
    return out


@contextmanager
def precision_mode(enabled):
    # Apply identical CUDA reduction policy to BOTH sides of factorial.
    from fizgig.families.lora import _LoraLowp
    from fizgig.training import muon
    old_bwd=_LoraLowp.backward
    old_poly=muon._zeropower_batched
    tf32=torch.backends.cuda.matmul.allow_tf32
    reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    old_precision=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        if enabled:
            _LoraLowp.backward=staticmethod(lowp_backward)
            muon._zeropower_batched=fp32_polynomial
        yield
    finally:
        _LoraLowp.backward=staticmethod(old_bwd)
        muon._zeropower_batched=old_poly
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32=tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=reduced
