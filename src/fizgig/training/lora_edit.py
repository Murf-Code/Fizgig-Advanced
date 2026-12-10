"""Gradient-free rank-one LoRA editing, inspired by Fan et al. arXiv:2611.21885v3.

Only the adapter's output factor B is edited: B' = B - a*u*(u.T @ B).
No dense base matrix, autograd, optimizer or rank expansion. This is an
external deterministic editor, not an autonomous self-rewriting model.
"""
from dataclasses import dataclass
import math

import torch


@torch.no_grad()
def contrast_direction(good, bad):
    """Unit direction between means of paired, matched-stratum activation vectors.

    Inputs are N x hidden, one equally weighted summary per case.
    A measured correlation is not a causal diagnosis.
    """
    if good.ndim != 2 or good.shape != bad.shape or good.shape[0] < 2 or not good.shape[1]:
        raise ValueError("need at least two matched activation pairs")
    a = good.detach().to(device="cpu", dtype=torch.float64)
    b = bad.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite activations")
    direction = (b - a).mean(dim=0)
    norm = direction.norm()
    if not torch.isfinite(norm) or norm.item() <= 1e-12:
        raise ValueError("no usable contrast direction")
    return direction / norm


@torch.no_grad()
def attenuate_output(up, direction, strength):
    """Return a native-dtype CPU copy of a projected LoRA up factor.

    Restrict to a conservative attenuation (0..0.25). At zero, preserve bits.
    Neither factor rank nor alpha changes; sign of direction is immaterial.
    """
    if up.ndim != 2 or not up.is_floating_point() or not up.numel():
        raise ValueError("expected a nonempty floating up factor")
    if direction.ndim != 1 or direction.numel() != up.shape[0]:
        raise ValueError("direction must match output coordinates")
    if not math.isfinite(strength) or not 0 <= strength <= 0.25:
        raise ValueError("strength must be between zero and 0.25")
    native = up.detach().to(device="cpu", copy=True)
    b = native.double()
    u = direction.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(b).all() or not torch.isfinite(u).all():
        raise ValueError("nonfinite edit input")
    norm = u.norm()
    if not torch.isfinite(norm) or norm.item() <= 1e-12:
        raise ValueError("invalid direction")
    if strength == 0:
        return native
    u = u / norm
    out = (b - strength * u[:, None] * (u @ b)[None, :]).to(native.dtype)
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite edit output")
    return out


@dataclass(frozen=True)
class LossGate:
    min_mean_gain: float = 0.001
    max_case_regression: float = 0.02
    loss_floor: float = 1e-8

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.min_mean_gain, self.max_case_regression, self.loss_floor))
                or self.min_mean_gain <= 0 or self.max_case_regression < 0 or self.loss_floor <= 0):
            raise ValueError("invalid loss gate")


def paired_gate(before, after, gate):
    """Lower is better. Require positive aggregate improvement AND bounded case regression.

    Each entry is an equally weighted source's loss (average repeated noise
    draws before calling). This is a screening gate, not a significance test.
    """
    a, b = list(before), list(after)
    if not a or len(a) != len(b):
        raise ValueError("paired losses must be nonempty and same length")
    if any(not math.isfinite(v) or v < 0 for v in a + b):
        raise ValueError("invalid paired losses")
    base = math.fsum(a) / len(a)
    edited = math.fsum(b) / len(b)
    gain = (base - edited) / max(base, gate.loss_floor)
    worst = max((y - x) / max(x, gate.loss_floor) for x, y in zip(a, b))
    return {"baseline_mean": base, "edited_mean": edited, "relative_gain": gain,
            "worst_case_regression": worst,
            "passed": gain >= gate.min_mean_gain and worst <= gate.max_case_regression}


def check_disjoint_sources(discovery, selection, confirmation):
    """Guard image/source leakage; caller must supply canonical source IDs."""
    groups = [set(g) for g in (discovery, selection, confirmation)]
    if any(not g or any(not isinstance(v, str) or not v for v in g) for g in groups):
        raise ValueError("each split needs nonempty source IDs")
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("source IDs overlap across research splits")
