"""Same-archive wide GEMM and optional fused bitplane decode.

No model-wide dense cache; each decoded slab is ephemeral. CUDA/Triton is
explicitly selected and never silently falls back. No change to codec bytes.
"""
import torch
import torch.nn.functional as F
import native_codec as codec
import geometry_codec as geo
import grouped_q6 as grouped
import q4_fast
import qh_overlay_runtime as overlay

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _plane(P, offset, shift, bit: tl.constexpr, valid):
        return ((tl.load(P + offset + bit, valid, other=0).to(tl.int32) >> shift) & 1) << bit

    @triton.jit
    def _q4(P, O, M: tl.constexpr, N: tl.constexpr, START: tl.constexpr,
            COUNT: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < COUNT
        row = START + i // N
        col = i % N
        tile = row // 128
        local = (row % 128) * N + col
        tile_rows = tl.minimum(128, M - tile * 128)
        offset = tile * (128 * (N // 2 + 2 * (N // 64)))
        code = offset + (local // 8) * 4
        shift = local % 8
        q = _plane(P, code, shift, 0, valid) | _plane(P, code, shift, 1, valid) | _plane(P, code, shift, 2, valid) | _plane(P, code, shift, 3, valid)
        sc = offset + tile_rows * N // 2 + 2 * (local // 64)
        lo = tl.load(P + sc, valid, other=0).to(tl.uint16)
        hi = tl.load(P + sc + 1, valid, other=0).to(tl.uint16)
        scale = (lo | (hi << 8)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        value = (q - 7).to(tl.float32) * scale.to(tl.float32)
        tl.store(O + i, value.to(tl.bfloat16), valid)

    @triton.jit
    def _hybrid(Q2, Q4, S, MASK, LOW, HIGH, O, N: tl.constexpr,
                START: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < COUNT
        ix = START * N + i
        group = ix // 64
        col = ix % 64
        high = tl.load(MASK + group, valid, other=0)
        a = valid & (~high)
        b = valid & high
        low_index = tl.load(LOW + group, a, other=0).to(tl.int32)
        high_index = tl.load(HIGH + group, b, other=0).to(tl.int32)
        off2 = low_index * 16 + (col // 8) * 2
        off4 = high_index * 32 + (col // 8) * 4
        shift = col % 8
        q2 = _plane(Q2, off2, shift, 0, a) | _plane(Q2, off2, shift, 1, a)
        q4 = _plane(Q4, off4, shift, 0, b) | _plane(Q4, off4, shift, 1, b) | _plane(Q4, off4, shift, 2, b) | _plane(Q4, off4, shift, 3, b)
        q = tl.where(high, q4 - 7, q2 * 2 - 3)
        scale = tl.load(S + group, valid, other=0).to(tl.float32)
        tl.store(O + i, (q.to(tl.float32) * scale).to(tl.bfloat16), valid)


def rows_for(s, budget_mib):
    m,n = s["shape"]
    if budget_mib <= 0 or budget_mib * 2**20 < min(128,m)*n*2:
        raise ValueError("decoded slab budget too small")
    return min(m, max(128, int(budget_mib*2**20//(256*n))*128))


def state(p,s):
    return overlay.prepare(p,s,codec._unpack) if s["codec"]==overlay.NAME else None


def decode(p,s,i,j,backend,prepared=None):
    m,n=s["shape"]
    if not 0<=i<j<=m or i%128 or (j!=m and j%128):
        raise ValueError("unaligned decode slab")
    if s["codec"] not in ("q4-had",overlay.NAME):
        raise ValueError("unsupported codec")
    if backend=="triton":
        if triton is None or not p.is_cuda:
            raise RuntimeError("Triton CUDA decode unavailable")
        out=torch.empty((j-i,n),device=p.device,dtype=torch.bfloat16)
        count=out.numel()
        grid=(triton.cdiv(count,1024),)
        if s["codec"]=="q4-had":
            _q4[grid](p,out,m,n,i,count,1024)
        else:
            q2,q4,sc,mask,lo,hi=prepared if prepared is not None else state(p,s)
            _hybrid[grid](q2,q4,sc,mask,lo,hi,out,n,i,count,1024)
        return out
    if backend!="torch":
        raise ValueError("unknown decoder")
    # Portable bounded scratch: write one output slab, decode in 128-row
    # storage tiles. Q4 uses byte-sized shifts instead of int32 unpack buffers.
    out=torch.empty((j-i,n),device=p.device,dtype=torch.bfloat16)
    if s["codec"]==overlay.NAME:
        prepared=prepared if prepared is not None else state(p,s)
    for k in range(i,j,128):
        e=min(k+128,j)
        if s["codec"]=="q4-had":
            off=geo._tile_bytes(s,k)
            cut=(e-k)*n//2
            codes=overlay.decode_codes(p[off:off+cut],4)-7
            sc=p[off+cut:off+geo._tile_bytes(s,e-k)].view(torch.bfloat16)
            w=(codes*sc.reshape(-1,1)).reshape(e-k,n)
        else:
            w=overlay.rows(prepared,s,k,e)
        out[k-i:e-i].copy_(w)
        del w
    return out


def forward(x,p,s,budget_mib,backend):
    if x.dtype!=torch.bfloat16: raise ValueError("BF16 required")
    with torch.autocast(x.device.type,enabled=False):
        z=q4_fast.rotate(x)
        m,n=s["shape"]
        rows=rows_for(s,budget_mib)
        prepared=state(p,s)
        if rows==m:
            return F.linear(z,decode(p,s,0,m,backend,prepared))
        y=torch.empty((*x.shape[:-1],m),device=x.device,dtype=x.dtype)
        for i in range(0,m,rows):
            j=min(i+rows,m)
            y[...,i:j]=F.linear(z,decode(p,s,i,j,backend,prepared))
        return y


def backward(dy,p,s,budget_mib,backend):
    if dy.dtype!=torch.bfloat16: raise ValueError("BF16 required")
    with torch.autocast(dy.device.type,enabled=False):
        m,n=s["shape"]
        rows=rows_for(s,budget_mib)
        prepared=state(p,s)
        if rows==m:
            dx=(dy@decode(p,s,0,m,backend,prepared)).float()
        else:
            dx=torch.zeros((*dy.shape[:-1],n),device=dy.device,dtype=torch.float32)
            for i in range(0,m,rows):
                j=min(i+rows,m)
                dx.add_((dy[...,i:j]@decode(p,s,i,j,backend,prepared)).float())
        return q4_fast.rotate(dx).to(dy.dtype)
