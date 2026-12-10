"""Streaming fixed-A direct readout correction for Latent Forge."""
import math
import torch

from fizgig.training.lora_edit import LossGate, check_disjoint_sources
from .controller import screen_candidates
from .challenges import residual
from .solvers import combine_directions


@torch.no_grad()
def fit_readout_cycle(backend, name, base, discovery, selection, confirmation, *,
                      damping=1e-3, radius=4., fractions=(1., .5, .25),
                      gate=LossGate(), max_stat_elements=2_000_000):
    """Fit the output factor using known sampled targets at a declared linear head.

    One discovery forward per case; retain only a rank-by-rank Gram matrix
    and rank-by-output cross product. Normalize by case output count and apply
    family loss weight, exactly as the shared objective does. The readout
    linearization is approximate in native low precision. Confirm by actual
    native forward passes; never persist a factor or change a base weight.
    """
    discovery, selection, confirmation = tuple(discovery), tuple(selection), tuple(confirmation)
    banks = (discovery, selection, confirmation)
    check_disjoint_sources(*([c.source_id for c in bank] for bank in banks))
    if any(len({c.source_id for c in bank}) != len(bank) for bank in banks):
        raise ValueError("one challenge per source required")
    if not math.isfinite(damping) or damping <= 0 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("positive finite damping and radius required")
    native = backend.read_factor(name)
    if base.shape != native.shape or base.dtype != native.dtype or not torch.isfinite(base).all():
        raise ValueError("invalid native base factor")
    base = base.detach().cpu().clone()
    out, rank = base.shape
    if rank * (rank + out) > max_stat_elements:
        raise MemoryError("readout sufficient statistics exceed budget")
    scale = next(t.scale for t in backend.targets() if t.name == name)
    gram = torch.zeros(rank, rank, dtype=torch.float64)
    cross = torch.zeros(rank, out, dtype=torch.float64)
    for case in discovery:
        q, pred = backend.readout_sample(name, base, case)
        err = residual(pred, case.target)
        if pred.shape[-1] != out or q.shape != (err.numel() // out, rank):
            raise ValueError("readout dimensions do not match factor")
        w = float(case.loss_weight)
        if not math.isfinite(w) or w <= 0:
            raise ValueError("invalid challenge weight")
        x = q.double() * scale
        e = err.reshape(-1, out)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite readout features")
        weight = w / err.numel()
        gram.addmm_(x.T, x, alpha=weight)
        cross.addmm_(x.T, e, alpha=weight)
    gram.diagonal().add_(damping)
    delta = torch.linalg.solve(gram, cross).T.contiguous()
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite readout correction")
    norm = float(delta.norm())
    if norm > radius:
        delta *= radius / norm
    return screen_candidates(base, ((f, combine_directions(base, [delta], torch.ones(1), fraction=f))
                                    for f in fractions),
                             selection, confirmation, backend.predictor(name), gate=gate)
