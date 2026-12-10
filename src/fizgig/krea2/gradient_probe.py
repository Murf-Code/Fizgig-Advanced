"""Matched explicit-noise Krea 2 Standard probes for isolated research models.

This is not an automatic training hook. Use a dedicated model with all base
weights frozen, no live optimizer, no existing gradients, and no block swap.
Callers supply pre-encoded representations and matching noise explicitly.
"""
from dataclasses import dataclass
import math
import time

import torch

from fizgig.training.gradient_profiler import compare, snapshot


@dataclass(frozen=True)
class ProbeInput:
    latent: torch.Tensor
    noise: torch.Tensor
    sigma: float
    source_id: str
    view_id: str
    noise_id: str


def _validate(sample, patch):
    z, e = sample.latent, sample.noise
    if z.ndim != 4 or z.shape[0] != 1 or z.shape != e.shape:
        raise ValueError("probe requires one image and same-shaped noise")
    if min(z.shape[-2:]) < patch or any(v % patch for v in z.shape[-2:]):
        raise ValueError("unaligned latent grid")
    if not math.isfinite(sample.sigma) or not 0 <= sample.sigma <= 1:
        raise ValueError("sigma must be the actual flow noise level in [0,1]")
    if not all(isinstance(v, str) and v for v in (sample.source_id, sample.view_id, sample.noise_id)):
        raise ValueError("explicit source, view and noise identifiers required")
    if not z.is_floating_point() or not e.is_floating_point():
        raise ValueError("floating latent and noise required")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def paired_standard_probe(driver, model, cond, reference, candidate, *,
                          conditioning_id, noise_relation, candidate_route=None,
                          max_snapshot_bytes=512 * 1024**2, group_of=None):
    """Return paired gradient metrics and explicit probe metadata.

    Same isolated model, same conditioning, no optimizer step. Caller owns
    pixel/latent preprocessing and cross-grid noise construction. A noise ID
    or relation label records provenance; it does not prove equivalent noise.
    Actual sigma is explicit, not silently reshifted by the driver.
    """
    if not torch.is_grad_enabled() or not model.training:
        raise ValueError("probe requires a training-mode model with autograd")
    if candidate_route is not None:
        raise ValueError("TREAD route probe belongs to the TREAD research branch")
    if driver.global_replay or getattr(model, "blocks_to_swap", 0):
        raise ValueError("initial probe qualifies isolated Standard only")
    if not isinstance(conditioning_id, str) or not conditioning_id or not isinstance(noise_relation, str) or not noise_relation:
        raise ValueError("conditioning and noise provenance required")
    patch = model.config.patch
    _validate(reference, patch)
    _validate(candidate, patch)
    if reference.source_id != candidate.source_id:
        raise ValueError("paired probes must use the same source image")
    pairs = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not pairs or any(p.grad is not None for _, p in pairs):
        raise ValueError("use an isolated trainable adapter with no existing gradients")
    device = pairs[0][1].device
    if any(p.device != device for _, p in pairs):
        raise ValueError("probe parameters must share one device")
    if reference.latent.device != device or candidate.latent.device != device:
        raise ValueError("probe latents must reside on the model device")
    # Preserve RNG of the participating devices; same seed for both graphs.
    # No stochastic optimizer steps or gradient accumulation.
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []

    def run(sample, route=None):
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(0)
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(0)
            t = torch.tensor([sample.sigma], dtype=torch.float32, device=device)
            _sync(device)
            start = time.perf_counter()
            extra = {"tread_route": route} if route is not None else {}
            loss = driver.loss_at(model, sample.latent, sample.noise, t, cond, **extra)
            if loss.ndim != 0 or not torch.isfinite(loss).item():
                raise ValueError("nonfinite or nonscalar probe loss")
            loss.backward()
            _sync(device)
            seconds = time.perf_counter() - start
            gradients = snapshot(pairs, max_bytes=max_snapshot_bytes)
            meta = {"source_id": sample.source_id, "view_id": sample.view_id,
                    "noise_id": sample.noise_id, "sigma": float(t.item()),
                    "latent_shape": list(sample.latent.shape),
                    "image_token_grid": [sample.latent.shape[-2] // patch, sample.latent.shape[-1] // patch],
                    "loss": float(loss.detach().item()), "forward_backward_seconds": seconds}
            if route is not None:
                meta["route"] = {"start": route.start, "end": route.end, "keep": list(route.keep)}
            if device.type == "cuda":
                meta["allocated_bytes_at_capture"] = torch.cuda.memory_allocated(device)
                meta["reserved_bytes_at_capture"] = torch.cuda.memory_reserved(device)
            return gradients, meta

    try:
        a, ma = run(reference)
        model.zero_grad(set_to_none=True)
        b, mb = run(candidate, candidate_route)
        return {"conditioning_id": conditioning_id, "noise_relation": noise_relation,
                "reference": ma, "candidate": mb, "metrics": compare(a, b, group_of=group_of)}
    finally:
        model.zero_grad(set_to_none=True)
