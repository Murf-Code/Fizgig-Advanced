"""Lossless Q4 nibble repacking and experimental direct packed BF16 GEMM.

The archive has one uint8 payload per matrix: contiguous row-major nibbles,
then original BF16 scales. All code and scale bits are preserved. No dense
weight cache, no dependency on a ring slot's previous contents.
"""
import torch
import torch.nn.functional as F
import native_codec as codec
import geometry_codec as geo
import q4_fast
from packed_wide import triton

NAME="q4-nibble-execution-v2"


def execution_spec(s):
    if s.get("codec")!="q4-had": raise ValueError("canonical Q4 required")
    return {**s,"codec":NAME}


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _decode(P, S, O, N: tl.constexpr, START: tl.constexpr, COUNT: tl.constexpr, B: tl.constexpr):
        i=tl.program_id(0)*B+tl.arange(0,B)
        valid=i<COUNT
        k=START*N+i
        byte=tl.load(P+k//2,valid,other=0).to(tl.int32)
        code=((byte>>((k%2)*4))&15)-7
        scale=tl.load(S+k//64,valid,other=0).to(tl.float32)
        tl.store(O+i,(code.to(tl.float32)*scale).to(tl.bfloat16),valid)

    @triton.jit
    def _gemm(A, P, S, O, T: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
              BACK: tl.constexpr, BT: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr):
        if BACK:
            K: tl.constexpr = M
            C: tl.constexpr = N
        else:
            K: tl.constexpr = N
            C: tl.constexpr = M
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        c = tl.program_id(1) * BO + tl.arange(0, BO)
        k0 = tl.arange(0, BK)
        acc = tl.full((BT, BO), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + k0
            a = tl.load(A + t[:,None]*K+k[None,:],
                        (t[:,None]<T)&(k[None,:]<K), other=0)
            if BACK:
                row = k[:,None]
                col = c[None,:]
            else:
                row = c[None,:]
                col = k[:,None]
            valid = (row<M)&(col<N)
            byte = tl.load(P+row*(N//2)+col//2, valid, other=0).to(tl.int32)
            code = ((byte >> ((col%2)*4)) & 15)-7
            scale = tl.load(S+row*(N//64)+col//64, valid, other=0)
            # Preserve reference BF16 rounding of each decoded weight.
            w = (code.to(tl.float32)*scale.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(a,w,acc)
        tl.store(O+t[:,None]*C+c[None,:],acc.to(tl.bfloat16),
                 (t[:,None]<T)&(c[None,:]<C))


def repack(p,s):
    if s["codec"]!="q4-had" or p.device.type!="cpu":
        raise ValueError("CPU Q4 archive required")
    codec.validate(p,s)
    if not p.is_contiguous(): raise ValueError("contiguous canonical payload required")
    m,n=s["shape"]
    q=torch.empty((m,n//2),dtype=torch.uint8)
    scales=torch.empty((m,n//64),dtype=torch.bfloat16)
    for i in range(0,m,128):
        j=min(i+128,m)
        off=geo._tile_bytes(s,i)
        cut=(j-i)*n//2
        # unpack integers only; do not round or refit scales.
        values=codec._unpack(p[off:off+cut],(j-i)*n,4).to(torch.uint8).reshape(j-i,n//2,2)
        sc=p[off+cut:off+geo._tile_bytes(s,j-i)].view(torch.bfloat16).reshape(j-i,n//64)
        if (values>14).any() or not torch.isfinite(sc).all() or (sc<0).any():
            raise ValueError("invalid Q4 codes/scales")
        q[i:j].copy_(values[...,0] | (values[...,1]<<4))
        scales[i:j].copy_(sc)
    return torch.cat((q.flatten(),scales.view(torch.uint8).flatten()))


def parts(p,s):
    m,n=s["shape"]
    cut=m*n//2
    if (s["codec"]!=NAME or s.get("group")!=64 or n%64 or min(m,n)<=0 or
        p.dtype!=torch.uint8 or p.ndim!=1 or not p.is_contiguous() or p.numel()!=cut+2*m*(n//64)):
        raise ValueError("invalid execution archive")
    return p[:cut].reshape(m,n//2),p[cut:].view(torch.bfloat16).reshape(m,n//64)


def restore(p,s):
    """Invert byte repacking, including BF16 scale payload bits."""
    q,sc=parts(p,s)
    m,n=s["shape"]
    chunks=[]
    for i in range(0,m,128):
        j=min(i+128,m)
        v=q[i:j]
        codes=torch.stack((v&15,v>>4),dim=-1).flatten()
        chunks.append(torch.cat((codec._pack(codes,4),sc[i:j].contiguous().view(torch.uint8).flatten())))
    return torch.cat(chunks)


def decode(p,s,i,j):
    q,sc=parts(p,s)
    m,n=s["shape"]
    if not 0<=i<j<=m: raise ValueError("invalid rows")
    v=q[i:j]
    code=torch.stack((v&15,v>>4),dim=-1).reshape(j-i,n//64,64).bfloat16()-7
    return (code*sc[i:j,:,None]).reshape(j-i,n)


def action(a,p,s,back=False,backend="triton",tile=(32,64,64,4)):
    if a.dtype!=torch.bfloat16 or a.device!=p.device: raise ValueError("same-device BF16 required")
    m,n=s["shape"]
    q,sc=parts(p,s)
    if a.shape[-1]!=(m if back else n): raise ValueError("incompatible action shape")
    with torch.autocast(a.device.type,enabled=False):
        x=a if back else q4_fast.rotate(a)
        if backend=="torch":
            w=decode(p,s,0,m)
            y=x@w if back else F.linear(x,w)
        elif backend=="triton":
            if triton is None or not a.is_cuda: raise RuntimeError("Triton CUDA required")
            k=m if back else n
            c=n if back else m
            x2=x.reshape(-1,k).contiguous()
            y=torch.empty((len(x2),c),device=a.device,dtype=a.dtype)
            bt,bo,bk,warps=tile
            _gemm[(triton.cdiv(len(x2),bt),triton.cdiv(c,bo))](x2,q,sc,y,len(x2),m,n,back,bt,bo,bk,num_warps=warps)
            y=y.reshape(*a.shape[:-1],c)
        else: raise ValueError("unknown backend")
        return q4_fast.rotate(y.float()).to(a.dtype) if back else y


def fused_decode(p,s,i,j):
    q,sc=parts(p,s)
    m,n=s["shape"]
    if triton is None or not p.is_cuda: raise RuntimeError("Triton CUDA required")
    if not 0<=i<j<=m: raise ValueError("invalid rows")
    out=torch.empty((j-i,n),device=p.device,dtype=torch.bfloat16)
    _decode[(triton.cdiv(out.numel(),1024),)](q,sc,out,n,i,out.numel(),1024)
    return out
