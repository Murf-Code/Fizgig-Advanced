"""Opt-in, read-only research measurements in named adapter coordinates.

No trainer hooks: callers must supply paired runs at the same model state.
Snapshots are CPU float32 copies; comparisons use bounded float64 chunks.
Missing gradients are errors, not zeros. No dense weight reconstruction.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Snapshot:
    tensors: dict
    kind: str


@torch.no_grad()
def snapshot(named_parameters, *, kind="gradient", max_bytes=512 * 1024**2):
    """Capture gradients or weights without changing model/optimizer state.

    Use only the intended trainable adapter factors, with stable names.
    Budget is for one CPU snapshot, not total process memory.
    """
    if kind not in ("gradient", "weight"):
        raise ValueError("invalid snapshot kind")
    if not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("invalid snapshot budget")
    pairs = list(named_parameters)
    if not pairs:
        raise ValueError("empty parameter selection")
    names = set()
    total = 0
    for name, p in pairs:
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("duplicate or invalid parameter name")
        names.add(name)
        t = p.grad if kind == "gradient" else p
        if t is None:
            raise ValueError(f"missing gradient: {name}")
        if t.layout != torch.strided or not t.is_floating_point():
            raise ValueError(f"unsupported tensor: {name}")
        total += t.numel() * 4
    if total > max_bytes:
        raise MemoryError(f"snapshot needs {total} bytes; budget {max_bytes}")
    out = {}
    for name, p in pairs:
        t = p.grad if kind == "gradient" else p
        if t.dtype == torch.float64:
            raise ValueError("float64 parameters not supported by float32 snapshot")
        out[name] = t.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
    return Snapshot(out, kind)


def _validate_pair(a, b):
    if a.kind != b.kind or not a.tensors or a.tensors.keys() != b.tensors.keys():
        raise ValueError("snapshot coordinates or kinds differ")
    for name, x in a.tensors.items():
        y = b.tensors[name]
        if x.shape != y.shape:
            raise ValueError(f"shape mismatch: {name}")
        if any(t.device.type != "cpu" or t.dtype != torch.float32 or not t.is_contiguous() for t in (x, y)):
            raise ValueError(f"invalid snapshot tensor: {name}")


@torch.no_grad()
def update_delta(before, after):
    """Actual parameter change (after-before), including optimizer effects.

    Before and after must refer to the same native coordinates. This is
    not an optimizer simulator; never step the live trainer just to probe.
    """
    _validate_pair(before, after)
    if before.kind != "weight":
        raise ValueError("update delta requires weight snapshots")
    return Snapshot({n: after.tensors[n] - x for n, x in before.tensors.items()}, "update")


def _metrics(s):
    aa, bb, ab, dd = s
    na, nb = math.sqrt(aa), math.sqrt(bb)
    return {
        "reference_norm": na,
        "candidate_norm": nb,
        "cosine": max(-1.0, min(1.0, ab / na / nb)) if na and nb else None,
        "relative_l2": math.sqrt(dd) / na if na else None,
        "norm_ratio": nb / na if na else None,
        "difference_norm": math.sqrt(dd),
    }


@torch.no_grad()
def compare(reference, candidate, *, group_of=None, chunk_elements=262144):
    """Compare global and per-group vectors, never average tensor cosines.

    A None cosine/ratio denotes an undefined zero-norm metric.
    group_of(name) can assign each factor to its transformer block.
    """
    _validate_pair(reference, candidate)
    if not isinstance(chunk_elements, int) or chunk_elements <= 0:
        raise ValueError("invalid chunk size")
    total = [0.0] * 4
    groups = {}
    for name in sorted(reference.tensors):
        a = reference.tensors[name].view(-1)
        b = candidate.tensors[name].view(-1)
        group = str(group_of(name)) if group_of else name
        sums = groups.setdefault(group, [0.0] * 4)
        for start in range(0, a.numel(), chunk_elements):
            x = a[start:start + chunk_elements].double()
            y = b[start:start + chunk_elements].double()
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError(f"nonfinite snapshot: {name}")
            d = y - x
            values = (x.dot(x).item(), y.dot(y).item(), x.dot(y).item(), d.dot(d).item())
            for i, v in enumerate(values):
                sums[i] += v
                total[i] += v
    return {"kind": reference.kind, "global": _metrics(total),
            "groups": {name: _metrics(s) for name, s in sorted(groups.items())}}
