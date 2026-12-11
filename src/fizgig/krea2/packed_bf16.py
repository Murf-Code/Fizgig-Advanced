"""Experimental shared q4-nibble-execution-v2 BF16 GEMM primitives.

No production dispatch. Callers supply rotated BF16 activations for forward,
and unrotated output gradients for transpose-aware input GEMM. Both consume
the same immutable row-major payload. No persistent dense or repacked weights.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F

PROTOCOL = "q4-nibble-execution-v2"
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    warps: int
    stages: int

    def validate(self):
        if self.m not in (16, 32, 64, 128) or self.n not in (16, 32, 64, 128):
            raise ValueError("Unsupported output tile")
        if self.k not in (32, 64, 128) or self.warps not in (4, 8) or self.stages not in (1, 2, 3):
            raise ValueError("Unsupported reduction tile")


# Separate search spaces: these are candidates, not qualified defaults.
FORWARD_TILES = (Tile(32, 64, 64, 4, 2), Tile(64, 64, 64, 4, 3),
                 Tile(64, 128, 32, 4, 3), Tile(128, 64, 32, 4, 3))
BACKWARD_TILES = (Tile(32, 64, 32, 4, 2), Tile(64, 64, 32, 4, 3),
                  Tile(64, 128, 32, 4, 3), Tile(32, 128, 64, 4, 2))


def parts(payload, shape):
    n, k = shape
    cut = n*k//2
    if min(n, k) <= 0 or k % 64 or payload.dtype != torch.uint8 or payload.ndim != 1 or not payload.is_contiguous() or payload.numel() != cut + 2*n*(k//64):
        raise ValueError("Invalid q4-nibble-execution-v2 payload")
    return payload[:cut].view(n, k//2), payload[cut:].view(torch.bfloat16).view(n, k//64)


def _validate(x, payload, shape, backward):
    q, s = parts(payload, shape)
    n, k = shape
    if x.ndim < 2 or x.dtype != torch.bfloat16 or x.device != payload.device or x.shape[-1] != (n if backward else k):
        raise ValueError("Same-device BF16 activation with matching feature dimension required")
    if not x.is_contiguous():
        raise ValueError("Contiguous input required; account for any caller-side copy")
    if x.numel() == 0:
        raise ValueError("Empty GEMM not supported")
    return q, s, x.reshape(-1, x.shape[-1])


def decode_rect(q, s, row_start, row_end, col_start, col_end):
    """Decode a rectangular slice in original rotated coordinates."""
    if not 0 <= row_start < row_end <= q.shape[0] or not 0 <= col_start < col_end <= q.shape[1]*2 or col_start%64 or col_end%64:
        raise ValueError("Invalid group-aligned rectangle")
    v = q[row_start:row_end, col_start//2:col_end//2]
    codes = torch.stack((v & 15, v >> 4), dim=-1).reshape(row_end-row_start, -1, 64)
    return ((codes.bfloat16()-7)*s[row_start:row_end, col_start//64:col_end//64,None]).reshape(row_end-row_start,col_end-col_start)


def complemented_view(payload, shape):
    """Research adapter for kernels decoding (v-8)*scale. Allocates on demand.

    This is a numerical mapping, NOT an assertion that an external kernel
    accepts negative scales or this layout. Never retain alongside GPU source.
    """
    q, s = parts(payload, shape)
    return q.bitwise_not(), -s


if triton is not None:
    @triton.jit
    def _packed_gemm(A, Q, S, O, M: tl.constexpr, N: tl.constexpr,
                     K: tl.constexpr, BACK: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr):
        # W is N x K. Forward computes A @ W.T; backward computes A @ W.
        R: tl.constexpr = N if BACK else K
        C: tl.constexpr = K if BACK else N
        rm = tl.program_id(0)*BM + tl.arange(0, BM)
        cn = tl.program_id(1)*BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0., tl.float32)
        for step in range(tl.cdiv(R, BK)):
            rr = step*BK + rk
            a = tl.load(A + rm[:, None]*R + rr[None, :],
                        (rm[:, None] < M) & (rr[None, :] < R), other=0)
            if BACK:
                wr = rr[:, None]
                wc = cn[None, :]
            else:
                wr = cn[None, :]
                wc = rr[:, None]
            valid = (wr < N) & (wc < K)
            byte = tl.load(Q + wr*(K//2) + wc//2, valid, other=0).to(tl.int32)
            code = ((byte >> ((wc%2)*4)) & 15)-7
            scale = tl.load(S + wr*(K//64) + wc//64, valid, other=0).to(tl.float32)
            # Match reference: integer times scale, rounded ONCE to BF16
            # before entering BF16 Tensor Core GEMM.
            w = (code.to(tl.float32)*scale).to(tl.bfloat16)
            acc = tl.dot(a, w, acc)
        tl.store(O + rm[:, None]*C + cn[None, :], acc.to(tl.bfloat16),
                 (rm[:, None] < M) & (cn[None, :] < C))


@torch.no_grad()
def fused(x, payload, shape, *, backward=False, tile=None):
    """Raw GEMM, no rotation. Explicit experimental path; never silently falls back."""
    q, s, a = _validate(x, payload, shape, backward)
    if triton is None or not x.is_cuda or torch.version.hip is not None or torch.cuda.get_device_capability(x.device)[0] < 8:
        raise RuntimeError("Experimental tiled GEMM requires NVIDIA SM80+ and Triton")
    tile = tile or (BACKWARD_TILES[0] if backward else FORWARD_TILES[0])
    tile.validate()
    n, k = shape
    m = a.shape[0]
    c = k if backward else n
    out = torch.empty((m,c), dtype=torch.bfloat16,device=x.device)
    with torch.cuda.device(x.device):
        _packed_gemm[(triton.cdiv(m,tile.m),triton.cdiv(c,tile.n))](
            a,q,s,out,m,n,k,backward,tile.m,tile.n,tile.k,
            num_warps=tile.warps,num_stages=tile.stages)
    return out.view(*x.shape[:-1],c)


@torch.no_grad()
def slabs(x, payload, shape, *, backward=False, slab_bytes=32*2**20):
    """Bounded decode + GEMM reference, partition output features not reduction.

    slab_bytes caps decoded BF16 weight slab alone, not allocator peak; eager
    unpack temporaries, output slabs and cuBLAS workspace are additional.
    No repeated BF16 accumulation across K partitions.
    """
    q,s,a = _validate(x,payload,shape,backward)
    n,k = shape
    c = k if backward else n
    if slab_bytes < (2*n*64 if backward else 2*k):
        raise ValueError("Slab budget smaller than one legal slab")
    width = (slab_bytes//(2*n)//64*64 if backward else slab_bytes//(2*k))
    out = torch.empty((a.shape[0],c),device=a.device,dtype=a.dtype)
    with torch.autocast(a.device.type,enabled=False):
        for start in range(0,c,width):
            end = min(c,start+width)
            if backward:
                w = decode_rect(q,s,0,n,start,end)
                block = a @ w
            else:
                w = decode_rect(q,s,start,end,0,k)
                block = F.linear(a,w)
            out[:,start:end].copy_(block)
            del w, block
    return out.view(*x.shape[:-1],c)


@torch.no_grad()
def dense_reference(x,payload,shape,*,backward=False):
    q,s,a = _validate(x,payload,shape,backward)
    n,k = shape
    with torch.autocast(a.device.type,enabled=False):
        w = decode_rect(q,s,0,n,0,k)
        out = a @ w if backward else F.linear(a,w)
    return out.view(*x.shape[:-1],out.shape[-1])


def _rotate(x, h, inverse=False):
    # Same numerical order as the trainer: BF16 forward, FP32 inverse,
    # then cast to BF16. H is the caller's original Sylvester transform.
    with torch.autocast(x.device.type,enabled=False):
        if inverse:
            return (x.float().reshape(-1,64) @ h.float()).reshape(x.shape).bfloat16()
        return (x.reshape(-1,64) @ h.bfloat16()).reshape(x.shape)


def _raw_action(x,p,shape,mode,back,tile,slab_bytes):
    if mode == "fused":
        return fused(x,p,shape,backward=back,tile=tile)
    if mode == "slabs":
        return slabs(x,p,shape,backward=back,slab_bytes=slab_bytes)
    if mode == "dense":
        return dense_reference(x,p,shape,backward=back)
    raise ValueError("Unknown experimental mode")


class _Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,h,shape,forward_mode,backward_mode,forward_tile,backward_tile,slab_bytes):
        ctx.save_for_backward(p,h)
        ctx.settings=(shape,backward_mode,backward_tile,slab_bytes)
        return _raw_action(_rotate(x,h).contiguous(),p,shape,forward_mode,False,forward_tile,slab_bytes)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        p,h=ctx.saved_tensors
        shape,mode,tile,budget=ctx.settings
        dx=_raw_action(dy.contiguous(),p,shape,mode,True,tile,budget)
        return _rotate(dx,h,inverse=True),None,None,None,None,None,None,None,None


def frozen_linear(x,payload,h,shape,*,forward_mode="dense",backward_mode="dense",
                  forward_tile=None,backward_tile=None,slab_bytes=32*2**20):
    """Research autograd adapter. Base payload is frozen; LoRA stays outside.

    Caller MUST retain immutable packed bytes through backward. Do not call
    on a mutable H2D ring slot until the real offloader lifetime is qualified.
    No automatic fallback, no production registration, no weight gradients.
    """
    if payload.requires_grad or h.requires_grad or h.shape!=(64,64) or h.device!=x.device:
        raise ValueError("Frozen payload and same-device fixed H64 required")
    _validate(x,payload,shape,False)
    return _Frozen.apply(x,payload,h,tuple(shape),forward_mode,backward_mode,
                         forward_tile,backward_tile,slab_bytes)
