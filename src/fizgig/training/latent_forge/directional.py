"""Model-independent, forward-only mathematical LoRA edits.

Column-vector convention: W is [out,in], A is [rank,in], B is [out,rank].
All solves are CPU float64. No dense update is materialized by the solvers.
"""
import math
import torch

from .solvers import _cpu64, _positive


def _scale(s):
    if not math.isfinite(s) or s == 0:
        raise ValueError("finite nonzero LoRA scale required")
    return float(s)


def _basis(u):
    u = _cpu64(u)
    if u.ndim != 2 or not u.numel() or u.shape[1] > u.shape[0]:
        raise ValueError("expected nonempty column basis")
    if not torch.allclose(u.T @ u, torch.eye(u.shape[1], dtype=u.dtype), atol=1e-6, rtol=1e-6):
        raise ValueError("directions must be orthonormal")
    return u


@torch.no_grad()
def directional_factors(u, strengths, transpose_action, *, scale=1.):
    """Signed projection of incumbent W: delta = U diag(strengths) U^T W.

    transpose_action(U) returns U^T W in ORIGINAL input coordinates.
    Positive strengths reinforce; negative suppress. Weight only, no bias.
    """
    u = _basis(u)
    strengths = _cpu64(strengths)
    s = _scale(scale)
    if strengths.shape != (u.shape[1],):
        raise ValueError("one signed strength per direction")
    a = _cpu64(transpose_action(u))
    if a.ndim != 2 or a.shape[0] != u.shape[1] or not a.numel():
        raise ValueError("invalid transpose action")
    return a.contiguous(), (u * (strengths / s)).contiguous()


@torch.no_grad()
def protected_mapping(keys, residuals, protected=None, *, preservation=1., damping=1e-4,
                      scale=1., max_anchors=512, max_rank=None, weights=None, protected_weights=None):
    """Solve ||D K-R||^2 + preservation ||D P||^2 + damping ||D||^2.

    Columns are anchors. Optional per-anchor weights multiply squared losses.
    Dual solve followed by compact QR/SVD: never build [out,in] delta.
    Rank truncation is explicit; returned discarded energy is in weight space.
    """
    _positive(damping, "damping")
    s = _scale(scale)
    if not math.isfinite(preservation) or preservation < 0:
        raise ValueError("invalid preservation")
    k, r = _cpu64(keys), _cpu64(residuals)
    if k.ndim != 2 or r.ndim != 2 or not k.numel() or not r.numel() or k.shape[1] != r.shape[1]:
        raise ValueError("unaligned keys and target residuals")
    def weighted(x, w):
        if w is None:
            return x
        w = _cpu64(w)
        if w.shape != (x.shape[1],) or (w <= 0).any():
            raise ValueError("invalid anchor weights")
        return x * w.sqrt()
    k, r = weighted(k, weights), weighted(r, weights)
    if protected is not None:
        p = _cpu64(protected)
        if p.ndim != 2 or p.shape[0] != k.shape[0]:
            raise ValueError("protected input dimension mismatch")
        p = weighted(p, protected_weights)
        k = torch.cat((k, math.sqrt(preservation)*p), 1)
        r = torch.cat((r, r.new_zeros(r.shape[0], p.shape[1])), 1)
    elif protected_weights is not None:
        raise ValueError("protected weights without protected anchors")
    if not isinstance(max_anchors, int) or k.shape[1] > max_anchors:
        raise ValueError("anchor budget exceeded")
    gram = k.T @ k
    gram.diagonal().add_(damping)
    # Delta = R (K^T K + lambda I)^-1 K^T.
    left = torch.linalg.solve(gram, r.T).T
    # Compress via two thin QR factors and small core SVD.
    ql, rl = torch.linalg.qr(left, mode="reduced")
    qr, rr = torch.linalg.qr(k, mode="reduced")
    u, sigma, vh = torch.linalg.svd(rl @ rr.T, full_matrices=False)
    n = sigma.numel()
    if max_rank is not None and (not isinstance(max_rank, int) or max_rank < 1):
        raise ValueError("invalid rank budget")
    rank = min(n, max_rank or n)
    root = sigma[:rank].sqrt()
    a = root[:, None] * (vh[:rank] @ qr.T)
    b = ((ql @ u[:, :rank]) * root) / s
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite mapping")
    energy = float(sigma.square().sum())
    return a.contiguous(), b.contiguous(), dict(rank=rank,
        discarded_energy_fraction=float(sigma[rank:].square().sum())/max(energy,1e-300))


@torch.no_grad()
def compose_incumbent_action(base_action, a, b, *, scale=1.):
    """Return transpose action of W+sBA for sequential (not additive) edits."""
    a, b = _cpu64(a).clone(), _cpu64(b).clone()
    s = _scale(scale)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError("invalid incumbent factors")
    def action(u):
        u = _cpu64(u)
        return _cpu64(base_action(u)) + s * ((u.T @ b) @ a)
    return action
