"""Deterministic CPU flow-matching challenge bank for Latent Forge."""
from dataclasses import dataclass
import hashlib
import math
import torch


@dataclass(frozen=True)
class Challenge:
    source_id: str
    seed: int
    sigma: float
    noisy: torch.Tensor
    target: torch.Tensor


@torch.no_grad()
def challenge(clean, *, source_id, seed, sigma):
    """Make exact sampled target using a private CPU RNG.

    Use native encoded clean latents; this does not encode images or apply a
    family-specific timestep shift. Sigma is the actual flow noise fraction.
    """
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source ID required")
    if not math.isfinite(sigma) or not 0 <= sigma <= 1:
        raise ValueError("sigma must be in [0,1]")
    if not clean.is_floating_point() or not clean.numel():
        raise ValueError("nonempty floating latent required")
    z = clean.detach().to("cpu", copy=True)
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite latent")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(z.shape, generator=g, dtype=z.dtype)
    return Challenge(source_id, int(seed), float(sigma),
                     (1 - sigma) * z + sigma * noise, noise - z)


def split_source_ids(ids, *, seed=0):
    """Deterministic source-level split; duplicate source IDs fail closed."""
    ids = list(ids)
    if len(ids) < 3 or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("need at least three distinct source IDs")
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(f"{seed}:{x}".encode()).digest(), x))
    n = len(ordered)
    hold = max(1, n // 5)
    return {"discovery": ordered[:n - 2 * hold],
            "selection": ordered[n - 2 * hold:n - hold],
            "confirmation": ordered[n - hold:]}


@torch.no_grad()
def residual(prediction, target):
    if prediction.shape != target.shape or not prediction.numel():
        raise ValueError("prediction and target shapes differ")
    e = target.detach().cpu().double() - prediction.detach().cpu().double()
    if not torch.isfinite(e).all():
        raise ValueError("nonfinite residual")
    return e
