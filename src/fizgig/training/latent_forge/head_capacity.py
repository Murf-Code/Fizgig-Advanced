"""CPU sufficient statistics for read-only output-head capacity diagnostics.

Every observation is one image/noise draw; average draws per source before
pooling. Statistics use float64 and actual native low-rank activations.
"""
import math
import torch


class HeadStats:
    def __init__(self, rank, out):
        self.g = torch.zeros(rank, rank, dtype=torch.float64)
        self.c = torch.zeros(rank, out, dtype=torch.float64)
        self.loss = 0.
        self.count = 0.

    def add(self, q, residual, weight=1.):
        x = q.reshape(-1, q.shape[-1]).cpu().double()
        e = residual.reshape(-1, residual.shape[-1]).cpu().double()
        if x.shape[0] != e.shape[0] or not x.numel() or weight <= 0:
            raise ValueError("invalid readout observation")
        if not torch.isfinite(x).all() or not torch.isfinite(e).all():
            raise ValueError("nonfinite readout observation")
        w = weight / e.numel()
        self.g.addmm_(x.T, x, alpha=w)
        self.c.addmm_(x.T, e, alpha=w)
        self.loss += w * float(e.square().sum())
        self.count += weight

    def merge(self, other):
        self.g += other.g
        self.c += other.c
        self.loss += other.loss
        self.count += other.count

    def solve(self, relative_damping=1e-5, cutoff=1e-10):
        if not self.count or self.loss <= 0:
            raise ValueError("empty or zero-residual readout statistics")
        eig, vec = torch.linalg.eigh(self.g / self.count)
        c = self.c / self.count
        largest = max(float(eig[-1]), 0.)
        keep = eig > max(largest * cutoff, 1e-30)
        z = vec.T @ c
        inv = torch.zeros_like(eig)
        inv[keep] = 1. / eig[keep]
        oracle = (vec @ (inv[:, None] * z)).T
        damping = max(float(eig.clamp_min(0).mean()) * relative_damping, 1e-30)
        direction = oracle if relative_damping == 0 else (vec @ (z / (eig.clamp_min(0) + damping)[:, None])).T
        return direction, {"oracle_relative_gain": self.gain(oracle),
                           "effective_rank": int(keep.sum()),
                           "eigenvalues": eig.tolist(), "damping": damping}

    def coefficients(self, b):
        d = b.cpu().double().T
        return float((d * self.c).sum()), max(0., float((d * (self.g @ d)).sum()))

    def gain(self, b):
        a, q = self.coefficients(b)
        return (2*a-q)/max(self.loss, 1e-30)

    def bounded(self, direction, residual_fraction=.25):
        _, q = self.coefficients(direction)
        limit = residual_fraction**2 * self.loss
        fraction = min(1., math.sqrt(limit/q)) if q > 0 else 1.
        return direction * fraction, fraction

    def choose_fraction(self, direction, max_fraction=2.):
        a, b = self.coefficients(direction)
        # Selection chooses the analytic fraction; never refit the direction.
        optimal = min(max_fraction, max(0., a/b)) if b > 0 else 0.
        options = sorted(set((0., .25, .5, 1., max_fraction, optimal)))
        return max(options, key=lambda f: self.gain(direction*f)), [
            {"fraction": f, "predicted_relative_gain": self.gain(direction*f)}
            for f in options]


def supervised_basis(cross, random_a):
    """Residual-covariance screening, not exact whitened reduced-rank ridge."""
    u, _, _ = torch.linalg.svd(cross.cpu().double(), full_matrices=False)
    rank = random_a.shape[0]
    if u.shape[1] < rank:
        raise ValueError("not enough supervised basis directions")
    a = u[:, :rank].T.contiguous()
    a *= float(random_a.double().norm()) / float(a.norm())
    return a.to(random_a.dtype)


def native_metrics(before, after, target):
    e = target.double() - before.double()
    d = after.double() - before.double()
    loss = float(e.square().mean())
    edited = float((e-d).square().mean())
    return {"baseline": loss, "edited": edited,
            "relative_gain": (loss-edited)/max(loss, 1e-30),
            "response_rms": float(d.square().mean().sqrt()),
            "changed_elements": int(torch.count_nonzero(d))}
