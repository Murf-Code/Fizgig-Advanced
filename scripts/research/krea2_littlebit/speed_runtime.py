"""Research-only packed execution. A replay-local decode cache is owned by autograd,
never by a ring pointer or by the model. Budget is reset per replay block.
"""
from contextvars import ContextVar
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import q4_fast
import q4_execution as ex
import packed_wide as wide
import qh_overlay_runtime as overlay
import native_codec as codec

MODES=("wide","reuse","direct32","direct64","direct128")
TILES={"direct32":(32,64,64,4),"direct64":(64,64,64,4),"direct128":(128,64,64,8)}
_budget=ContextVar("packed_replay_budget",default=None)


@contextmanager
def replay_scope(mib):
    if mib<0: raise ValueError("negative replay cache budget")
    token=_budget.set([mib*2**20])
    try: yield
    finally: _budget.reset(token)


def reserve(s):
    b=_budget.get()
    m,n=s["shape"]
    needed=m*n*2
    if b is None or needed>b[0]: return False
    b[0]-=needed
    return True


def dense(p,s,backend):
    m,n=s["shape"]
    if s["codec"]==ex.NAME:
        return ex.fused_decode(p,s,0,m) if backend=="triton" else ex.decode(p,s,0,m)
    return wide.decode(p,s,0,m,backend)


def action(x,p,s,mode,back=False,backend="triton",cached=None):
    if mode not in MODES: raise ValueError("invalid speed mode")
    if mode in TILES:
        if s["codec"]!=ex.NAME: raise ValueError("direct requires execution Q4")
        return ex.action(x,p,s,back=back,backend=backend,tile=TILES[mode])
    with torch.autocast(x.device.type,enabled=False):
        w=cached if cached is not None else dense(p,s,backend)
        if back: return q4_fast.rotate((x@w).float()).to(x.dtype)
        return F.linear(q4_fast.rotate(x),w)


class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,mode,backend):
        # Cache only when called inside explicitly scoped block replay and x needs a cotangent.
        keep=mode=="reuse" and ctx.needs_input_grad[0] and reserve(s)
        w=dense(p,s,backend) if keep else None
        ctx.save_for_backward(p,w)
        ctx.settings=s,mode,backend
        return action(x,p,s,mode,backend=backend,cached=w)

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        p,w=ctx.saved_tensors
        s,mode,backend=ctx.settings
        return action(dy,p,s,mode,True,backend,w),None,None,None,None


def _forward(self,x):
    y=Frozen.apply(q4_fast.training_input(x),self.weight.data,self._compact_spec,*self._speed_config)
    return y if self.bias is None else y+self.bias.to(y.dtype)


def install(mod,p,s,mode,backend="triton"):
    if mode not in MODES: raise ValueError("unsupported speed mode")
    if s["shape"]!=[mod.out_features,mod.in_features]: raise ValueError("shape mismatch")
    if s["codec"]==ex.NAME: ex.parts(p,s)
    elif s["codec"]==overlay.NAME and mode in ("wide","reuse"): overlay.validate(p,s,codec._unpack)
    else: raise ValueError("invalid speed archive/mode")
    mod.weight=torch.nn.Parameter(p,requires_grad=False)
    mod._compact_spec=s
    mod._speed_config=(mode,backend)
    mod.forward=_forward.__get__(mod,type(mod))
