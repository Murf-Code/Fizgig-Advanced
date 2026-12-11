"""Selected packed Q4 training runtime, extracted from the tested LittleBit reuse_rotation path.

Frozen row-major nibble weights; BF16 decode/GEMM; dense H64 rotation with
FP32 backward rotation. No research-only global observers, alternate codecs,
or mode switches. Replay-local weight cache and group-local rotation reuse.
CPU torch backend is for tests; CUDA requires Triton.
"""
from contextvars import ContextVar
from contextlib import contextmanager
from functools import lru_cache
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .refined_int4_archive import ARCHIVE_PROTOCOL as NAME, REPLAY_CACHE_MIB

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _decode(P, S, O, N: tl.constexpr, START: tl.constexpr, COUNT: tl.constexpr, B: tl.constexpr):
        i=tl.program_id(0)*B+tl.arange(0,B)
        valid=i<COUNT
        k=START*N+i
        byte=tl.load(P+k//2,valid,other=0).to(tl.int32)
        code=((byte>>((k%2)*4))&15)-7
        scale=tl.load(S+k//64,valid,other=0).to(tl.float32)
        tl.store(O+i,(code.to(tl.float32)*scale).to(tl.bfloat16),valid)

def parts(p,s):
    m,n=s["shape"]
    cut=m*n//2
    if (s["codec"]!=NAME or s.get("group")!=64 or n%64 or min(m,n)<=0 or
        p.dtype!=torch.uint8 or p.ndim!=1 or not p.is_contiguous() or p.numel()!=cut+2*m*(n//64)):
        raise ValueError("invalid execution archive")
    return p[:cut].reshape(m,n//2),p[cut:].view(torch.bfloat16).reshape(m,n//64)

def decode(p,s,i,j):
    q,sc=parts(p,s)
    m,n=s["shape"]
    if not 0<=i<j<=m: raise ValueError("invalid rows")
    v=q[i:j]
    code=torch.stack((v&15,v>>4),dim=-1).reshape(j-i,n//64,64).bfloat16()-7
    return (code*sc[i:j,:,None]).reshape(j-i,n)

def fused_decode(p,s,i,j):
    q,sc=parts(p,s)
    m,n=s["shape"]
    if triton is None or not p.is_cuda: raise RuntimeError("Triton CUDA required")
    if not 0<=i<j<=m: raise ValueError("invalid rows")
    out=torch.empty((j-i,n),device=p.device,dtype=torch.bfloat16)
    _decode[(triton.cdiv(out.numel(),1024),)](q,sc,out,n,i,out.numel(),1024)
    return out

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

def training_input(x):
    if x.dtype==torch.bfloat16:
        return x
    if x.dtype==torch.float32 and torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type)==torch.bfloat16:
        return x.bfloat16()
    raise ValueError("packed H64 training requires BF16 or active BF16 autocast")

_budget = ContextVar("refined_int4_replay_budget", default=None)
_rotation = ContextVar("refined_int4_rotation_scope", default=None)

@contextmanager
def rotation_scope():
    slot=[]
    token=_rotation.set(slot)
    try: yield
    finally:
        slot.clear()
        _rotation.reset(token)

def forward_rotate(x):
    slot = _rotation.get()
    identity = None
    if slot is not None and x.dtype == torch.bfloat16:
        try:
            stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None
            identity = (x._version, stream)
        except RuntimeError:
            pass
        if identity is not None and slot and slot[0] is x and slot[1] == identity:
            return slot[2]
    y = rotate(x)
    if identity is not None:
        slot[:] = [x, identity, y]
    return y

def wrap_group(module):
    # Scope is one invocation; no graph, tensor, or ring pointer survives it.
    original=module.forward
    def scoped(*args,**kwargs):
        with rotation_scope(): return original(*args,**kwargs)
    module.forward=scoped
    return original

@contextmanager
def replay_scope(mib=REPLAY_CACHE_MIB):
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

def dense(p, s, backend):
    m, _ = s["shape"]
    if backend == "triton":
        return fused_decode(p, s, 0, m)
    if backend == "torch" and not p.is_cuda:
        return decode(p, s, 0, m)
    raise ValueError("unsupported Refined INT4 decode backend")


def action(x, p, s, back=False, backend="triton", cached=None):
    if x.dtype != torch.bfloat16 or p.device != x.device:
        raise ValueError("same-device BF16 required")
    with torch.autocast(x.device.type, enabled=False):
        w = cached if cached is not None else dense(p, s, backend)
        if back:
            return rotate((x @ w).float()).to(x.dtype)
        return F.linear(forward_rotate(x), w)


class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, s, backend):
        keep = ctx.needs_input_grad[0] and reserve(s)
        w = dense(p, s, backend) if keep else None
        ctx.save_for_backward(p, w)
        ctx.settings = s, backend
        return action(x, p, s, backend=backend, cached=w)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        p, w = ctx.saved_tensors
        s, backend = ctx.settings
        return action(dy, p, s, True, backend, w), None, None, None


def _forward(self, x):
    y = Frozen.apply(training_input(x), self.weight.data, self._refined_int4_spec, self._refined_int4_backend)
    return y if self.bias is None else y + self.bias.to(y.dtype)


def install(mod, p, s, backend="triton"):
    if backend not in ("triton", "torch"):
        raise ValueError("unsupported Refined INT4 backend")
    if s["shape"] != [mod.out_features, mod.in_features]:
        raise ValueError("shape mismatch")
    parts(p, s)
    mod.weight = torch.nn.Parameter(p, requires_grad=False)
    mod._refined_int4_spec = s
    mod._refined_int4_backend = backend
    mod.forward = _forward.__get__(mod, type(mod))
