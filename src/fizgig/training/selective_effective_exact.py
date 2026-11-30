"""Reference-order Astra CSE experiment.

Reuse identical intermediate matrix products without reassociating operations,
changing rank cutoffs, adding tolerances or replacing the union-span QR.
Reference remains authoritative until exact term and decision parity and
worthwhile timing have been measured on the target platform.
"""
import math
import torch
from fizgig.training.selective_effective_score import _basis

@torch.no_grad()
def pair_terms(a, b, a0, b0, ga, gb, scale, *, overlap_tol=.02):
    """Return dot, squared norms, visible displacement energy, consistency.
    Shapes: A [r,n], B [m,r]. No m-by-n matrix is materialized.
    """
    a, b, a0, b0, ga, gb = [x.detach().to(device="cpu", dtype=torch.float64)
                            for x in (a,b,a0,b0,ga,gb)]
    if not math.isfinite(scale) or scale == 0:
        return None
    if not all(bool(torch.isfinite(x).all()) for x in (a,b,a0,b0,ga,gb)):
        return None
    u, sb, rb = _basis(b)
    v, sa, la = _basis(a.T)
    gbl, rga = gb @ la, rb.T @ ga
    h = gbl / sa / scale
    k = rga / sb[:, None] / scale
    m1, m2 = u.T @ h, k @ v
    overlap = float((m1-m2).norm()) / max(float(h.norm()), float(k.norm()), 1e-300)
    null_b = float((gb - gbl @ la.T).norm()) / max(float(gb.norm()),1e-300)
    null_a = float((ga - rb @ rga).norm()) / max(float(ga.norm()),1e-300)
    error = max(overlap, null_a, null_b)
    if not math.isfinite(error):
        return None
    # Orthogonal pieces; average overlapping estimates only for approximate
    # compatible gradients. The acceptance threshold is experimental.
    hp, kp = h-u@m1, k-m2@v.T
    m = (m1+m2)*.5
    ql = torch.linalg.qr(torch.cat((b,b0),dim=1),mode="reduced").Q
    qr = torch.linalg.qr(torch.cat((a.T,a0.T),dim=1),mode="reduced").Q
    qb, ar0 = ql.T@b, a0@qr
    c = scale*((ql.T@(b-b0))@ar0+qb@((a-a0)@qr))
    uc, vc = ql.T@u, qr.T@v
    zc = (ql.T@hp)@vc.T + uc@(kp@qr) + uc@m@vc.T
    utc, cv = uc.T@c, c@vc
    pc = uc@utc + cv@vc.T - uc@(utc@vc)@vc.T
    d2 = float(c.square().sum())
    ref = abs(scale)*(float((qb@(a@qr)).norm())+
                      float(((ql.T@b0)@ar0).norm()))
    if math.sqrt(d2) <= 1e-12*max(ref,1e-300):
        d2, dot, p2 = 0., 0., 0.
    else:
        dot, p2 = float((zc*c).sum()), float(pc.square().sum())
    z2 = float(hp.square().sum()+kp.square().sum()+m.square().sum())
    if not all(math.isfinite(x) for x in (dot,d2,z2,p2)):
        return None
    return {"dot":dot,"d2":d2,"z2":z2,"p2":p2,
            "consistency_error":error,"compatible":error<=overlap_tol}

