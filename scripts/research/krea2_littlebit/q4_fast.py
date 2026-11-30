"""Opt-in Q4 numerical gate. Archive and native training dispatch unchanged."""
from functools import lru_cache
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import native_codec as codec
import grouped_q6 as grouped
import geometry_codec as geo


@lru_cache(maxsize=4)
def matrices(device):
    # Only the small fixed transform is cached, never weight data.
    h=torch.ones((1,1),dtype=torch.float32,device="cpu")
    for _ in range(6):
        h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    h=(h/8).to(device)
    hb=h.bfloat16()
    if h.is_cuda:
        torch.cuda.current_stream(h.device).synchronize()
    return h,hb


def rotate(x):
    h,hb=matrices(x.device)
    if x.dtype==torch.bfloat16:
        return (x.reshape(-1,64)@hb).reshape(x.shape)
    if x.dtype==torch.float32:
        return (x.reshape(-1,64)@h).reshape(x.shape)
    raise ValueError("fast Q4 requires BF16 or FP32 rotation")


def tiles(p,s,dtype,down):
    m,n=s["shape"]
    rows=1024 if down else 512
    slab=torch.empty((min(rows,m),n),device=p.device,dtype=dtype) if down else None
    for i in range(0,m,rows):
        j=min(i+rows,m)
        if down:
            for k in range(i,j,256):
                e=min(k+256,j)
                slab[k-i:e-i].copy_(grouped.decode(p,s,k,e,dtype,True))
            yield i,j,slab[:j-i]
        else:
            yield i,j,grouped.decode(p,s,i,j,dtype,True)


def forward(x,p,s,down):
    if x.dtype!=torch.bfloat16:
        raise ValueError("fast Q4 forward requires BF16")
    with torch.autocast(x.device.type,enabled=False):
        z=rotate(x)
        if not down:
            return torch.cat([F.linear(z,w) for i,j,w in tiles(p,s,z.dtype,down)],dim=-1)
        y=torch.empty((*x.shape[:-1],s["shape"][0]),device=x.device,dtype=x.dtype)
        for i,j,w in tiles(p,s,z.dtype,down):
            y[...,i:j]=F.linear(z,w)
        return y


def backward(dy,p,s,down,fp32_partial):
    if dy.dtype!=torch.bfloat16:
        raise ValueError("fast Q4 backward requires BF16")
    with torch.autocast(dy.device.type,enabled=False):
        dx=torch.zeros((*dy.shape[:-1],s["shape"][1]),device=dy.device,dtype=torch.float32)
        for i,j,w in tiles(p,s,dy.dtype,down):
            d=dy[...,i:j]
            if fp32_partial:
                v=torch.mm(d.reshape(-1,j-i),w,out_dtype=torch.float32).reshape(dx.shape)
            else:
                v=(d@w).float()
            dx.add_(v)
            del v
        return rotate(dx).to(dy.dtype)


class FastFrozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,down,fp32_partial):
        ctx.save_for_backward(p)
        ctx.config=(s,down,fp32_partial)
        return forward(x,p,s,down)

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        p,=ctx.saved_tensors
        s,down,fp32_partial=ctx.config
        return backward(dy,p,s,down,fp32_partial),None,None,None,None


def training_input(x):
    if x.dtype==torch.bfloat16:
        return x
    if x.dtype==torch.float32 and torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type)==torch.bfloat16:
        return x.bfloat16()
    raise ValueError("packed H64 training requires BF16 or active BF16 autocast")


def _fast_forward(self,x):
    down,fp32_partial=self._fast_q4_config
    y=FastFrozen.apply(training_input(x),self.weight.data,self._compact_spec,down,fp32_partial)
    return y if self.bias is None else y+self.bias.to(y.dtype)


def install_fast(module,p,s,key,fp32_partial=False):
    if s["codec"]!="q4-had":
        raise ValueError("Q4-only fast candidate")
    codec.install(module,p,s)
    module._fast_q4_config=(key.endswith(".mlp.down.weight"),fp32_partial)
    module.forward=_fast_forward.__get__(module,type(module))
