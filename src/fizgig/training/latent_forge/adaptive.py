"""Bounded accepted-update memory; no new model evaluations for basis construction."""
import torch
from .solvers import _cpu64, random_factor_directions


@torch.no_grad()
def adaptive_directions(base, history, *, count=8, seed=0, reuse=3,
                        max_basis_elements=2_000_000, active_mask=None):
    """Reuse recent accepted deltas, then explore their orthogonal complement.

    A native factor mask can exclude silent A coordinates on cold starts.
    History is supplied newest first; collinear/zero vectors are discarded.
    No validation or confirmation examples are inspected.
    """
    b=_cpu64(base)
    if not isinstance(count,int) or not 1<=count<=32 or not isinstance(reuse,int) or not 0<=reuse<count:
        raise ValueError("invalid adaptive direction counts")
    if b.numel()*count>max_basis_elements:
        raise MemoryError("adaptive basis exceeds element budget")
    mask=torch.ones(b.numel(),dtype=torch.bool) if active_mask is None else active_mask.detach().cpu().flatten()
    if mask.dtype!=torch.bool or mask.numel()!=b.numel() or int(mask.sum())<count:
        raise ValueError("invalid active direction mask")
    q=[]
    def add(value):
        v=_cpu64(value)
        if v.shape!=b.shape:
            raise ValueError("history shape mismatch")
        v=v.flatten().clone()
        v[~mask]=0
        original=float(v.norm())
        if original==0:
            return
        for _ in range(2):
            for u in q:
                v-=torch.dot(v,u)*u
        norm=float(v.norm())
        if norm>1e-10*original:
            q.append(v/norm)
    if reuse:
        for d in history:
            add(d)
            if len(q)>=reuse:
                break
    g=torch.Generator().manual_seed(int(seed))
    for _ in range(count*4):
        if len(q)==count:
            break
        v=torch.randn(b.shape,generator=g,dtype=torch.float64)
        add(v)
    if len(q)!=count:
        raise ValueError("could not construct full adaptive basis")
    return tuple(v.reshape(b.shape) for v in q)
