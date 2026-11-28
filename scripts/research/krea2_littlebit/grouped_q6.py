"""Research-only Q4/Q6 compute grouping; preserve the original 128-row archive."""
import torch
import torch.nn.functional as F
import geometry_codec as geo
import native_codec as codec


def decode(p, s, start, end, dtype, batched):
    m, n = s["shape"]
    t = geo.TILE
    if s["codec"] not in ("q4-had","q6-had") or start % t or end > m or start >= end or (end != m and end % t):
        raise ValueError("invalid Q4/Q6 compute tile")
    if not batched:
        return torch.cat([geo._decode_tile(p, s, i, min(i+t, end), dtype, codec._unpack)
                          for i in range(start, end, t)], dim=0)
    # Every archive tile contains its own bit planes followed by its scales.
    # Batch only full storage tiles; the final partial tile has a different stride.
    full = (end-start)//t
    chunks = []
    if full:
        stride = geo._tile_bytes(s, t)
        offset = geo._tile_bytes(s, start)
        body = p[offset:offset+full*stride].reshape(full, stride)
        bits = int(s["codec"][1])
        cut = t*n*bits//8
        q = codec._unpack(body[:, :cut].contiguous().flatten(), full*t*n, bits)
        scale = body[:, cut:].contiguous().view(torch.bfloat16).reshape(full*t, n//64, 1).to(dtype)
        chunks.append(((q.reshape(full*t,n//64,64)-((1<<(bits-1))-1)).to(dtype)*scale).reshape(full*t,n))
    tail = start+full*t
    if tail < end:
        chunks.append(geo._decode_tile(p,s,tail,end,dtype,codec._unpack))
    return chunks[0] if len(chunks)==1 else torch.cat(chunks,dim=0)


def forward(x,p,s,rows,batched=True):
    if rows < geo.TILE or rows % geo.TILE:
        raise ValueError("compute rows must be a positive multiple of storage rows")
    z=geo.hadamard(x)
    m,n=s["shape"]
    return torch.cat([F.linear(z,decode(p,s,i,min(i+rows,m),z.dtype,batched))
                      for i in range(0,m,rows)],dim=-1)


def backward(dy,p,s,rows,batched=True):
    if rows < geo.TILE or rows % geo.TILE:
        raise ValueError("compute rows must be a positive multiple of storage rows")
    m,n=s["shape"]
    dx=torch.zeros((*dy.shape[:-1],n),device=dy.device,dtype=torch.float32)
    for i in range(0,m,rows):
        j=min(i+rows,m)
        dx.add_((dy[...,i:j]@decode(p,s,i,j,dy.dtype,batched)).float())
    return geo.hadamard(dx).to(dy.dtype)


# Opt-in research adapter for the numerical preflight only. Native training
# dispatch stays unchanged until the full-model gates have passed.
class GroupedFrozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,rows,batched):
        ctx.save_for_backward(p)
        ctx.config=(s,rows,batched)
        return forward(x,p,s,rows,batched)

    @staticmethod
    def backward(ctx,dy):
        p,=ctx.saved_tensors
        s,rows,batched=ctx.config
        return backward(dy,p,s,rows,batched),None,None,None,None


def _grouped_forward(self,x):
    rows,batched=self._grouped_compute
    y=GroupedFrozen.apply(x,self.weight.data,self._compact_spec,rows,batched)
    return y if self.bias is None else y+self.bias.to(y.dtype)


def install_grouped(module,p,s,key):
    if s["codec"]!="q4-had":
        raise ValueError("Measured grouping policy is Q4-only")
    codec.install(module,p,s)
    # Shape-family policy from the block-0 RTX4070Ti benchmark.
    # No persistent dense decode or device-pointer cache.
    module._grouped_compute=(1024,False) if key.endswith(".mlp.down.weight") else (512,True)
    module.forward=_grouped_forward.__get__(module,type(module))
