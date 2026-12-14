"""Fail closed at numerical safety boundaries, without changing valid updates."""
import math
import torch


class NumericalError(RuntimeError):
    """An invalid training value; do not retry or publish this checkpoint."""


def _finite_flag(tensor):
    t = tensor.detach()
    # Several float8 formats do not implement isfinite on CPU/CUDA.
    if str(t.dtype).startswith("torch.float8"):
        t = t.float()
    return torch.isfinite(t).all()


def require_finite(tensor, where):
    if not bool(_finite_flag(tensor)):
        raise NumericalError(f"[numerical safety] nonfinite {where}; training stopped")


def require_finite_tensors(tensors, where):
    # Aggregate on each device; only synchronize once per device on the healthy path.
    groups = {}
    for name, t in tensors:
        if torch.is_tensor(t) and (t.is_floating_point() or t.is_complex()):
            groups.setdefault(t.device, []).append((name, t.detach()))
    for group in groups.values():
        flags = torch.stack([_finite_flag(t) for _, t in group])
        if not bool(flags.all()):
            bad = [name for (name, _), ok in zip(group, flags.cpu().tolist()) if not ok]
            raise NumericalError(f"[numerical safety] nonfinite {where}: {bad[:8]}; training stopped")


# Emergency numerical limits, not tuning targets or VRAM admission estimates.
# Healthy diffusion LoRA factors are normally orders of magnitude smaller.
# These intentionally loose bounds target finite catastrophic corruption.
ADAPTER_FACTOR_LIMIT = 1024.0
ADAPTER_DELTA_RMS_LIMIT = 100.0


@torch.no_grad()
def require_healthy_adapter(tensors, where, *, pairs=()):
    """Reject catastrophic finite adapter values before they reach another forward.

    One min/max reduction per factor, one synchronization per device. Use a
    cheap upper bound to screen scaled BA products; only suspicious pairs
    need a CPU FP64 rank-space Gram calculation. No dense weight matrix,
    persistent GPU copy, optimizer substitution or silent weight editing.
    """
    groups = {}
    for name, t in tensors:
        if not torch.is_tensor(t) or not t.is_floating_point():
            continue
        if t.numel() == 0:
            continue
        groups.setdefault(t.device, []).append((name, t.detach()))
    pair_groups = {}
    for name, a_name, b_name, a, b, scale in pairs:
        if a.device != b.device or not math.isfinite(float(scale)):
            raise NumericalError(f"[numerical safety] invalid adapter pair {name} ({where})")
        pair_groups.setdefault(a.device, []).append((name, a_name, b_name, a, b, abs(float(scale))))
    for device, group in groups.items():
        maxima = {}
        for name, t in group:
            lo, hi = torch.aminmax(t)
            maxima[name] = torch.maximum(lo.abs(), hi.abs()).float()
        names = list(maxima)
        checks = [maxima[name] for name in names]
        pair_checks = pair_groups.get(device, [])
        for name, ka, kb, a, b, scale in pair_checks:
            # Every entry of BA is at most rank * max(|A|) * max(|B|).
            checks.append(maxima[ka] * maxima[kb] * (a.shape[0] * scale))
        values = torch.stack(checks).cpu().tolist()
        for name, value in zip(names, values):
            if not math.isfinite(value) or value > ADAPTER_FACTOR_LIMIT:
                raise NumericalError(f"[numerical safety] catastrophic adapter factor {name}: "
                                     f"max_abs={value:.6g} ({where}); training stopped; "
                                     "restore the last healthy checkpoint")
        for (name, _, _, a, b, scale), upper in zip(pair_checks, values[len(names):]):
            if upper <= ADAPTER_DELTA_RMS_LIMIT:
                continue
            # ||BA||_F^2 = tr((B^T B)(A A^T)). Compute only rank-space
            # products, preserving cancellation and avoiding a dense BA.
            aa, bb = a.detach().to("cpu", torch.float64), b.detach().to("cpu", torch.float64)
            gram_a, gram_b = aa @ aa.T, bb.T @ bb
            sq = max(0., float((gram_a * gram_b).sum()))
            rms = scale * math.sqrt(sq / (a.shape[1] * b.shape[0]))
            if not math.isfinite(rms) or rms > ADAPTER_DELTA_RMS_LIMIT:
                raise NumericalError(f"[numerical safety] catastrophic effective LoRA delta {name}: "
                                     f"rms={rms:.6g} ({where}); training stopped; "
                                     "restore the last healthy checkpoint")


@torch.no_grad()
def checked_clip_grad_norm(parameters, max_norm, where):
    """Use PyTorch's normal clipping unless its reduction overflows."""
    params = [p for p in parameters if p.grad is not None]
    if not params:
        raise NumericalError(f"[numerical safety] no optimizer gradients ({where}); training stopped")
    if max_norm:
        try:
            return torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
    grads = [(str(i), p.grad) for i, p in enumerate(params)]
    require_finite_tensors(grads, f"gradients before optimizer ({where})")
    if not max_norm:
        return None
    # This path is exceptional. FP64 avoids overflow from squaring FP32/BF16 values.
    norm = math.hypot(*(float(torch.linalg.vector_norm(g.detach(), dtype=torch.float64))
                        for _, g in grads))
    if not math.isfinite(norm):
        raise NumericalError(f"[numerical safety] gradient norm overflow ({where}); training stopped")
    factor = min(1.0, float(max_norm) / (norm + 1e-6))
    for _, g in grads:
        g.copy_((g.double() * factor).to(g.dtype))
    return torch.tensor(norm, dtype=torch.float64, device=params[0].device)


def require_finite_score(value, where):
    if not math.isfinite(float(value)):
        raise NumericalError(f"[numerical safety] nonfinite {where}; training stopped")


def tensor_leaves(value, name=""):
    if torch.is_tensor(value):
        yield name, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from tensor_leaves(child, f"{name}/{key}")
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from tensor_leaves(child, f"{name}/{i}")


def save_finite_safetensors(tensors, path, metadata=None):
    import os
    import tempfile
    from safetensors.torch import save_file
    require_finite_tensors(tensors.items(), f"checkpoint {path}")
    fd, tmp = tempfile.mkstemp(prefix=".fizgig-save-", suffix=".safetensors", dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        save_file(tensors, tmp, metadata=metadata)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
