"""Frozen Q2/Q4 H64 replacement operator, bounded decode, no persistent dense weights.

The on-disk planes retain the exact screened representation: selected 16x64
tiles, row-major groups, one BF16 scale per group, packed mask. Equal shape
implies equal payload length across blocks even when masks differ.
"""
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import geometry_codec as geo
import hadamard_scale_core as hs
import qh_overlay_core as core

NAME="qh-overlay3"
TILE=128


def spec(m,n):
    plan=core.plans(m,n,24,reserve=1024)
    return {"codec":NAME,"shape":[m,n],"group":64,"tile_rows":16,
            "high_tiles":plan["tile_count"]}


def lengths(s):
    m,n=s["shape"]
    high=s["high_tiles"]*16
    groups=m*n//64
    return (groups-high)*16,high*32,groups*2,(groups//16+7)//8


def parts(p,s):
    a,b,c,d=lengths(s)
    m,n=s["shape"]
    return (p[:a].reshape(-1,16),p[a:a+b].reshape(-1,32),
            p[a+b:a+b+c].view(torch.bfloat16).reshape(m,n//64),p[a+b+c:])


def mask_bits(mask,m,n,unpack):
    count=m//16*(n//64)
    return unpack(mask,count,1).bool().reshape(m//16,n//64)


def validate(p,s,unpack):
    m,n=s["shape"]
    if s!=spec(m,n) or p.dtype!=torch.uint8 or p.ndim!=1 or not p.is_contiguous() or p.numel()!=sum(lengths(s)):
        raise ValueError("invalid overlay payload/spec")
    q2,q4,scales,mask=parts(p,s)
    if not torch.isfinite(scales).all() or (scales<0).any():
        raise ValueError("invalid overlay scales")
    raw=unpack(mask,mask.numel()*8,1)
    count=m//16*(n//64)
    if int(raw[:count].sum())!=s["high_tiles"] or raw[count:].any():
        raise ValueError("invalid overlay mask population/padding")
    # Code 15 is forbidden by the symmetric Q4 codebook. Check packed bit
    # planes directly (all four bits set at the same position).
    for rows in q4.split(32768):
        planes=rows.reshape(-1,8,4)
        if (planes[...,0]&planes[...,1]&planes[...,2]&planes[...,3]).any():
            raise ValueError("reserved Q4 code")


def assemble(s,c2,c4,scales,mask,pack,unpack):
    m,n=s["shape"]
    g=core.groups(mask)
    if mask.dtype!=torch.bool or mask.shape!=(m//16,n//64) or int(mask.sum())!=s["high_tiles"]:
        raise ValueError("invalid overlay mask")
    if c2.shape!=(m,n) or c4.shape!=(m,n) or scales.shape!=(m,n//64):
        raise ValueError("invalid overlay code shape")
    if c2.dtype!=torch.uint8 or c4.dtype!=torch.uint8 or scales.dtype!=torch.bfloat16:
        raise ValueError("invalid overlay dtypes")
    if (c2>3).any() or (c4>14).any():
        raise ValueError("invalid overlay codes")
    def packed(c,b,selected):
        return torch.cat([pack(t,b) for t in c.reshape(m,n//64,64)[selected].split(8192)])
    p=torch.cat((packed(c2,2,~g),packed(c4,4,g),scales.contiguous().view(torch.uint8).flatten(),pack(mask,1)))
    validate(p,s,unpack)
    return p


@torch.no_grad()
def encode(w,pack,unpack):
    if w.ndim!=2 or w.dtype!=torch.bfloat16 or w.device.type!="cpu" or not torch.isfinite(w).all():
        raise ValueError("finite raw CPU BF16 required")
    m,n=w.shape
    s=spec(m,n)
    c2=torch.empty_like(w,dtype=torch.uint8)
    c4=torch.empty_like(c2)
    s2=torch.empty((m,n//64),dtype=torch.bfloat16)
    s4=torch.empty_like(s2)
    scores=[]
    for i in range(0,m,TILE):
        j=min(i+TILE,m)
        z=geo.hadamard(w[i:j].float())
        a,sa=hs.initial_codes(z,2,tile=8192)
        b,sb=geo.fitted_codes(z.reshape(j-i,n//64,64),4,False)
        b=b.reshape(j-i,n)
        d2=hs.decode(a,sa,2).float()
        d4=((b.reshape(j-i,n//64,64).bfloat16()-7)*sb[...,None]).reshape_as(z).float()
        delta=((d4-z).square()-(d2-z).square()).reshape(-1,16,n//64,64).sum((1,3))
        scores.append(delta)
        c2[i:j]=a; c4[i:j]=b; s2[i:j]=sa; s4[i:j]=sb
    mask=core.select(torch.cat(scores),s["high_tiles"])
    return assemble(s,c2,c4,torch.where(core.groups(mask),s4,s2),mask,pack,unpack),s


def prepare(p,s,unpack):
    q2,q4,scales,packed=parts(p,s)
    m,n=s["shape"]
    mask=core.groups(mask_bits(packed,m,n,unpack)).flatten()
    # GPU-side fixed shape ranks; no nonzero or scalar reads in forward.
    lo=((~mask).long().cumsum(0)-1).clamp(0,len(q2)-1)
    hi=(mask.long().cumsum(0)-1).clamp(0,len(q4)-1)
    return q2,q4,scales,mask.reshape(m,n//64),lo.reshape(m,n//64),hi.reshape(m,n//64)


def decode_codes(p,bits):
    # 8 code groups per H64, each has bits planes of eight packed values.
    # Keep integer intermediates byte-sized, convert to BF16 before scaling.
    words=p.reshape(-1,8,bits)
    shifts=torch.arange(8,device=p.device,dtype=torch.uint8)
    out=torch.zeros((len(words),8,8),device=p.device,dtype=torch.uint8)
    for b in range(bits):
        out |= (((words[...,b,None]>>shifts)&1)<<b)
    return out.reshape(-1,64).bfloat16()


def rows(state,s,i,j):
    q2,q4,scales,mask,lo,hi=state
    m,n=s["shape"]
    if not 0<=i<j<=m:
        raise ValueError("invalid decode row slab")
    a=decode_codes(q2.index_select(0,lo[i:j].flatten()),2)*2-3
    b=decode_codes(q4.index_select(0,hi[i:j].flatten()),4)-7
    v=torch.where(mask[i:j].reshape(-1,1),b,a)
    return (v*scales[i:j].reshape(-1,1)).reshape(j-i,n)


def forward(x,p,s,unpack):
    if x.dtype!=torch.bfloat16:
        raise ValueError("overlay training requires BF16 input")
    import q4_fast
    with torch.autocast(x.device.type,enabled=False):
        z=q4_fast.rotate(x)
        state=prepare(p,s,unpack)
        m,n=s["shape"]
        y=torch.empty((*x.shape[:-1],m),dtype=x.dtype,device=x.device)
        for i in range(0,m,256):
            j=min(i+256,m)
            y[...,i:j]=F.linear(z,rows(state,s,i,j))
        return y


def backward(dy,p,s,unpack):
    if dy.dtype!=torch.bfloat16:
        raise ValueError("overlay training requires BF16 cotangent")
    import q4_fast
    with torch.autocast(dy.device.type,enabled=False):
        m,n=s["shape"]
        state=prepare(p,s,unpack)
        dx=torch.zeros((*dy.shape[:-1],n),device=dy.device,dtype=torch.float32)
        for i in range(0,m,256):
            j=min(i+256,m)
            dx.add_((dy[...,i:j]@rows(state,s,i,j)).float())
        return q4_fast.rotate(dx).to(dy.dtype)


class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,unpack):
        ctx.save_for_backward(p)
        ctx.config=(s,unpack)
        return forward(x,p,s,unpack)

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        p,=ctx.saved_tensors
        s,unpack=ctx.config
        return backward(dy,p,s,unpack),None,None,None


def _forward(self,x):
    import native_codec as codec
    from q4_fast import training_input
    y=Frozen.apply(training_input(x),self.weight.data,self._compact_spec,codec._unpack)
    return y if self.bias is None else y+self.bias.to(y.dtype)


def install(module,p,s):
    import native_codec as codec
    validate(p,s,codec._unpack)
    if s["shape"]!=[module.out_features,module.in_features]:
        raise ValueError("overlay Linear dimensions mismatch")
    module.weight=torch.nn.Parameter(p,requires_grad=False)
    module._compact_spec=s
    module.forward=_forward.__get__(module,type(module))
