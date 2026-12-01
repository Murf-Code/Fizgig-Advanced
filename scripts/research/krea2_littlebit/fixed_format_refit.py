"""Offline fixed-layout Q4/Q2-Q4 refit. No training-runtime imports at startup.

Inputs to fit_projection are already in rotated teacher coordinates. x/g
must be from a predeclared fit split, not selection/confirmation.
"""
import math
import torch
from hadamard_scale_core import ScaleSystem, solve
from hadamard_combined_core import Fit

WEIGHTS = (.2, .4, .4)
KEYS = tuple(f"blocks.{b}.{p}.weight" for b in (0,14,27)
             for p in ("attn.wk","attn.wo","mlp.up","mlp.down"))


def signed(q, high):
    return torch.where(high[...,None], q.to(torch.int16)-7, 2*q.to(torch.int16)-3)


def check(q, s, high):
    if (q.ndim != 3 or q.shape[-1] != 64 or min(q.shape) <= 0
            or q.dtype != torch.uint8 or s.dtype != torch.bfloat16
            or high.dtype != torch.bool or s.shape != q.shape[:2]
            or high.shape != s.shape or q.device != s.device or high.device != s.device):
        raise ValueError("invalid fixed-format group tensors")
    if (q > torch.where(high[...,None],14,3)).any():
        raise ValueError("illegal code")
    if not torch.isfinite(s).all() or (s < 0).any():
        raise ValueError("invalid scales")
    if not torch.isfinite(decode(q,s,high)).all():
        raise ValueError("nonfinite decoded weights")


def decode(q,s,high):
    return (signed(q,high).bfloat16()*s[...,None]).reshape(q.shape[0],-1)


def unpack_payload(p,spec):
    """Read exact execution bytes, not a new quantization of the raw teacher."""
    import q4_execution as ex
    import qh_overlay_runtime as ov
    import native_codec as nc
    if p.device.type != "cpu":
        raise ValueError("CPU archive required")
    m,n = spec["shape"]
    if spec["codec"] == ex.NAME:
        q,s = ex.parts(p,spec)
        codes = torch.stack((q&15,q>>4),-1).reshape(m,n//64,64)
        high = torch.ones_like(s,dtype=torch.bool)
    elif spec["codec"] == ov.NAME:
        ov.validate(p,spec,nc._unpack)
        lo,hi,s,mask = ov.parts(p,spec)
        high = ov.mask_bits(mask,m,n,nc._unpack).repeat_interleave(16,dim=0)
        codes = torch.empty((m,n//64,64),dtype=torch.uint8)
        for plane,bits,selected in ((lo,2,~high),(hi,4,high)):
            # Chunk unpacking to bound int32 scratch.
            ids = selected.flatten().nonzero().flatten()
            for i in range(0,len(ids),8192):
                j = min(i+8192,len(ids))
                codes.view(-1,64)[ids[i:j]] = nc._unpack(
                    plane[i:j].flatten(),(j-i)*64,bits).byte().reshape(-1,64)
    else:
        raise ValueError("expected saved Q4 execution or overlay archive")
    check(codes,s,high)
    return codes.clone(),s.clone(),high.clone()


def pack_payload(original,spec,q,s,high):
    import q4_execution as ex
    import qh_overlay_runtime as ov
    import native_codec as nc
    _,_,old_high = unpack_payload(original,spec)
    check(q,s,high)
    if q.device.type != "cpu" or not torch.equal(high,old_high):
        raise ValueError("precision mask/layout must stay fixed")
    m,n = spec["shape"]
    if spec["codec"] == ex.NAME:
        v = q.reshape(m,n//2,2)
        p = torch.cat(((v[...,0]|(v[...,1]<<4)).flatten(),
                       s.contiguous().view(torch.uint8).flatten()))
        actual = ex.decode(p,spec,0,m)
    else:
        # Keep the original mask bytes, pack selected groups in original order.
        _,_,_,mask = ov.parts(original,spec)
        pieces=[]
        for bits,selected in ((2,~high),(4,high)):
            ids=selected.flatten().nonzero().flatten()
            pieces.append(torch.cat([nc._pack(q.reshape(-1,64)[ix],bits)
                                     for ix in ids.split(8192)]))
        p=torch.cat((*pieces,s.contiguous().view(torch.uint8).flatten(),mask))
        ov.validate(p,spec,nc._unpack)
        state=ov.prepare(p,spec,nc._unpack)
        actual=torch.cat([ov.rows(state,spec,i,min(i+128,m)) for i in range(0,m,128)])
    if p.shape != original.shape or p.dtype != original.dtype:
        raise ValueError("payload changed size or dtype")
    if not torch.equal(actual,decode(q,s,high)):
        raise ValueError("execution decode mismatch")
    return p


def normalized_panels(z, panels):
    """Pool teacher/residual energy within strata, then average strata equally.

    panels is a sequence of (stratum, source_cluster, rotated_x, teacher_g).
    Equal source weight within stratum; equal capture weight within source;
    equal row weight within capture. Require complete source x stratum grid.
    This deliberately rejects missing strata rather than silently reweighting.
    """
    if not panels:
        raise ValueError("empty calibration panels")
    grouped={}
    for t,source,x,g in panels:
        if (x.ndim!=2 or g.ndim!=2 or len(x)==0 or len(g)!=len(x)
                or x.shape[1]!=z.shape[1] or g.shape[1]!=z.shape[0]):
            raise ValueError("invalid aligned panel")
        grouped.setdefault(t,{}).setdefault(source,[]).append((x,g))
    sources=set(next(iter(grouped.values())))
    if any(set(v)!=sources for v in grouped.values()):
        raise ValueError("incomplete source/stratum coverage")
    xs,gs=[],[]
    for t in sorted(grouped):
        xx,gg=[],[]
        for source in sorted(sources):
            captures=grouped[t][source]
            for x,g in captures:
                factor=1/math.sqrt(len(sources)*len(captures)*len(x))
                xx.append(x.to(z)*factor); gg.append(g.to(z)*factor)
        x,g=torch.cat(xx),torch.cat(gg)
        xe=(x@z.T).square().sum(dtype=torch.float64)
        ge=(g@z).square().sum(dtype=torch.float64)
        if not all(torch.isfinite(e) and e>0 for e in (xe,ge)):
            raise ValueError("invalid stratum teacher energy")
        xs.append(x/xe.sqrt()); gs.append(g/ge.sqrt())
    return torch.cat(xs),torch.cat(gs)


class FixedScaleSystem(ScaleSystem):
    """Reuse normal/adjoint/CG with explicit per-group signed codes.

    All-zero Q4 groups have no scale leverage; pin their null coordinates
    by setting a harmless unit preconditioner (zero RHS and matvec).
    """
    def __init__(self,z,x,g,q,high):
        self.z,self.x,self.g=z,x,g
        m,n=z.shape
        self.v=signed(q,high).to(z)
        fit=Fit(z,x,g,WEIGHTS,device=z.device,dtype=z.dtype)
        self.k=fit.k
        a,b,c=self.k
        xg=x.reshape(len(x),n//64,64).transpose(0,1).contiguous()
        vg=self.v.transpose(0,1).contiguous()
        local=((vg@(xg.transpose(1,2)@xg))*vg).sum(-1).T
        diag=(a+c*fit.gn[:,None])*self.v.square().sum(-1)+b*local
        self.diag=torch.where(self.v.square().sum(-1)==0,1.,diag)
        if not torch.isfinite(self.diag).all() or not (self.diag>0).all():
            raise ValueError("invalid scale preconditioner")


def score(fit,q,s,high):
    e,f,g=fit.residual(decode(q,s,high))
    values=[float(t.square().sum(dtype=torch.float64))*k/w
            for t,k,w in zip((e,f,g),fit.k,WEIGHTS)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite score")
    return dict(weight=values[0],forward=values[1],backward=values[2],
                objective=sum(w*v for w,v in zip(WEIGHTS,values)))


@torch.no_grad()
def refit_scales(fit,q,s,high,maxiter=30):
    system=FixedScaleSystem(fit.z,fit.x,fit.g,q,high)
    proposal,info=solve(system,s,maxiter=maxiter)
    before=score(fit,q,s,high)
    for f in (1.,.5,.25,.125,.0625):
        candidate=(s.to(proposal)+f*(proposal-s.to(proposal))).clamp_min(0).bfloat16()
        if not torch.isfinite(candidate).all() or not torch.isfinite(decode(q,candidate,high)).all():
            continue
        after=score(fit,q,candidate,high)
        if after["objective"] < before["objective"]-1e-12:
            return candidate,dict(before=before,after=after,fraction=f,solver=info)
    return s.clone(),dict(before=before,after=before,fraction=0.,solver=info)


@torch.no_grad()
def sweep(fit,q,s,high,block=128,seed=42,max_blocks=None):
    """One row-block sweep, exact BF16 replacement values and joint delta."""
    if block<1 or (max_blocks is not None and max_blocks<1): raise ValueError("invalid block size/count")
    q=q.clone()
    E,F,G=fit.residual(decode(q,s,high))
    before=fit.loss((E,F,G)); a,b,c=fit.k
    order=torch.randperm(len(q),generator=torch.Generator().manual_seed(seed)).to(q.device)
    accepted=0
    for i,ix in enumerate(order.split(block)):
        if max_blocks is not None and i>=max_blocks: break
        old=decode(q[ix],s[ix],high[ix]).to(fit.z)
        h=fit.gradient((E,F,G),ix); diag=fit.diagonal(ix)
        best=torch.zeros_like(old); new=q[ix].reshape_as(old).clone()
        change=torch.zeros_like(old)
        for code in range(15):
            levels=torch.where(high[ix],code-7,2*code-3).bfloat16()
            value=(levels*s[ix])[...,None].expand_as(q[ix]).reshape_as(old).to(fit.z)
            delta=value-old
            legal=(high[ix] | (code<=3))[...,None].expand_as(q[ix]).reshape_as(old)
            cost=2*delta*h+diag*delta.square()
            better=legal & (cost<best) & torch.isfinite(cost)
            best=torch.where(better,cost,best)
            new=torch.where(better,code,new)
            change=torch.where(better,delta,change)
        ids=(best.flatten() < -1e-15).nonzero().flatten()
        ids=ids[torch.argsort(best.flatten()[ids],stable=True)]
        count=len(ids)
        while count:
            mask=torch.zeros_like(old,dtype=torch.bool)
            mask.view(-1)[ids[:count]]=True
            v=change*mask
            fv=fit.x@v.T; gv=fit.g[:,ix]@v
            delta=float(2*(v*h).sum(dtype=torch.float64)+a*v.square().sum(dtype=torch.float64)
                        +b*fv.square().sum(dtype=torch.float64)+c*gv.square().sum(dtype=torch.float64))
            if math.isfinite(delta) and delta < -1e-15:
                E[ix]+=v; F[:,ix]+=fv; G+=gv
                q[ix]=torch.where(mask,new,q[ix].reshape_as(old)).reshape_as(q[ix])
                accepted+=count
                break
            count//=2
    check(q,s,high)
    after=fit.loss(fit.residual(decode(q,s,high)))
    tol=1e-9 if fit.z.dtype==torch.float64 else 2e-6
    if abs(after-fit.loss((E,F,G)))>tol or after>before+tol:
        raise ValueError("joint sweep residual mismatch")
    return q,dict(before=before,after=after,accepted=accepted)


@torch.no_grad()
def fit_projection(z,x,g,q,s,high,maxiter=30,code_sweep=False):
    """Fit only. No selection or confirmation access; return independent arms."""
    check(q,s,high)
    if maxiter<1 or z.shape!=(q.shape[0],q.shape[1]*64):
        raise ValueError("invalid fit geometry or iteration limit")
    z,x,g=(t.to(device=q.device,dtype=torch.float64) for t in (z,x,g))
    if not all(torch.isfinite(t).all() for t in (z,x,g)):
        raise ValueError("nonfinite fit input")
    fit=Fit(z,x,g,WEIGHTS,device=z.device,dtype=z.dtype)
    base=score(fit,q,s,high)
    ss,info=refit_scales(fit,q,s,high,maxiter)
    result={"control":(q.clone(),s.clone(),base),
            "scale_only":(q.clone(),ss,info["after"])}
    diagnostics={"scale":info}
    if code_sweep:
        qq,di=sweep(fit,q,ss,high)
        sf,si=refit_scales(fit,qq,ss,high,maxiter)
        if si["after"]["objective"] > info["after"]["objective"]:
            # The accumulated-delta tolerance is for diagnostics, not permission
            # to promote a numerically worse fit.
            qq,sf,final=q.clone(),ss.clone(),info["after"]
        else:
            final=si["after"]
        result["scale_code"]=(qq,sf,final)
        diagnostics.update(sweep=di,refit=si)
    return result,diagnostics
