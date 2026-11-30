"""Read-only pre-step guard for the hash-pinned Round 13 research optimizers.

Does not replace or edit the recovered optimizer sources or change valid updates.
One host finite decision per device, no retained full-factor scratch.
"""
import math
import torch

@torch.no_grad()
def validate_r13_step(opt):
    groups = opt.param_groups
    scales = opt._adapter_scales
    if len(groups) != len(scales):
        raise ValueError("R13 requires one adapter scale per pair")
    # The pinned implementation may store clipping configuration on the object,
    # in defaults or in groups. Check every exposed setting before any step.
    clips = [v for v in [getattr(opt, "tangent_clip", None),
                         opt.defaults.get("tangent_clip"),
                         *(g.get("tangent_clip") for g in groups)] if v is not None]
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in clips):
        raise ValueError("Invalid R13 tangent clip configuration")
    if opt.clips_internally and (not clips or any(float(v) <= 0 for v in clips)):
        raise ValueError("R13 internal clipping requires a finite positive threshold")
    checks = {}
    for i, (group, scale) in enumerate(zip(groups, scales)):
        if not math.isfinite(float(scale)):
            raise ValueError(f"R13 pair {i} has invalid adapter scale")
        params = group["params"]
        if len(params) != 2:
            raise ValueError(f"R13 pair {i} must contain two factors")
        a,b = params
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                or a.device != b.device or a.dtype != b.dtype):
            raise ValueError(f"R13 pair {i} has incompatible factors")
        if (a.grad is None) != (b.grad is None):
            raise ValueError(f"R13 pair {i} has incomplete gradients")
        if a.grad is None:
            continue
        if scale != 0:
            lr = group["lr"] * opt.magnitude_scale
            cap = group["max_delta_norm"] * opt.magnitude_scale / scale
            if not math.isfinite(lr) or lr < 0 or not math.isfinite(cap) or cap <= 0:
                raise ValueError(f"R13 pair {i} has invalid learning rate or effective cap")
        for p in (a,b):
            g = p.grad
            if (g.shape != p.shape or g.device != p.device or g.dtype != p.dtype
                    or g.layout != torch.strided):
                raise ValueError(f"R13 pair {i} has incompatible gradient")
            checks.setdefault(p.device, []).extend((torch.isfinite(p).all(), torch.isfinite(g).all()))
    for device, flags in checks.items():
        if not bool(torch.stack(flags).all()):
            raise FloatingPointError(f"Nonfinite R13 active factors or gradients on {device}; no update applied")

def install_r13_preflight(opt):
    def before_step(optimizer, args, kwargs):
        # Closures may generate gradients after this guard. Not supported by the
        # research trainer; fail closed instead of validating stale gradients.
        if kwargs.get("closure") is not None or (len(args) > 1 and args[1] is not None):
            raise ValueError("Guarded R13 does not support optimizer closures")
        validate_r13_step(optimizer)
    opt.register_step_pre_hook(before_step)
