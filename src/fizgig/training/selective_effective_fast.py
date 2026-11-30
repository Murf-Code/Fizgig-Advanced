"""Research candidate: evaluate Astra's terms without union-span QR.

Keep the reference SVD rank handling and use a guarded Gram contraction only
for the historical displacement norm. The projected products are thin.
No production caller uses this candidate until real-probe validation.
"""
import math
import torch
from fizgig.training.selective_effective_score import _basis, pair_terms as reference

@torch.no_grad()
def pair_terms(a,b,a0,b0,ga,gb,scale,*,overlap_tol=.02, metrics=None):
    a,b,a0,b0,ga,gb=[x.detach().to(device='cpu',dtype=torch.float64) for x in (a,b,a0,b0,ga,gb)]
    if not math.isfinite(scale) or scale==0: return None
    if not all(bool(torch.isfinite(x).all()) for x in (a,b,a0,b0,ga,gb)): return None
    def fallback():
        if metrics is not None:
            metrics["fallbacks"] = metrics.get("fallbacks", 0) + 1
        return reference(a,b,a0,b0,ga,gb,scale,overlap_tol=overlap_tol)
    # Python's scale**2 can overflow (or underflow) before the normal fallback.
    if abs(scale) > 1e150 or abs(scale) < 1e-150:
        return fallback()
    u,sb,rb=_basis(b); v,sa,la=_basis(a.T)
    gbl=gb@la; rga=rb.T@ga
    h=gbl/sa/scale; k=rga/sb[:,None]/scale
    m1,m2=u.T@h,k@v
    overlap=float((m1-m2).norm())/max(float(h.norm()),float(k.norm()),1e-300)
    null_b=float((gb-gbl@la.T).norm())/max(float(gb.norm()),1e-300)
    null_a=float((ga-rb@rga).norm())/max(float(ga.norm()),1e-300)
    error=max(overlap,null_a,null_b)
    if not math.isfinite(error): return None
    hp,kp=h-u@m1,k-m2@v.T; m=(m1+m2)*.5
    l=torch.cat((b-b0,b),dim=1); r=torch.cat((a0,a-a0),dim=0)
    gram=(l.T@l)*(r@r.T)
    d2=float(gram.sum())*scale**2
    bound=float(gram.abs().sum())*scale**2
    # Conservative fallback near cancellation or tiny displacement.
    if not math.isfinite(d2) or d2 <= 1e-4*max(bound,1e-300):
        return fallback()
    ref_bound=abs(scale)*(float(b.norm())*float(a.norm())+float(b0.norm())*float(a0.norm()))
    if math.sqrt(d2)<=1e-6*max(ref_bound,1e-300):
        return fallback()
    dv=scale*(l@(r@v)); ud=scale*((u.T@l)@r); mid=u.T@dv
    perp=dv-u@mid
    dot=float((hp*dv).sum()+(kp*ud).sum()+(m*mid).sum())
    p2=float(ud.square().sum()+perp.square().sum())
    z2=float(hp.square().sum()+kp.square().sum()+m.square().sum())
    if not all(math.isfinite(x) for x in (dot,d2,z2,p2)) or p2<=1e-12*d2 or p2>d2*(1+1e-8):
        return fallback()
    if abs(dot)<=1e-10*math.sqrt(d2)*math.sqrt(z2) or abs(error-overlap_tol)<=1e-10:
        return fallback()
    return dict(dot=dot,d2=d2,z2=z2,p2=p2,consistency_error=error,compatible=error<=overlap_tol)
