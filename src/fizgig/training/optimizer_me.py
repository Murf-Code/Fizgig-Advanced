"""Opt-in bounded optimizer recipes from Matrix research, not default replacements."""
import math

BOUNDED_ME = ("adamw_me", "lion_me", "ademamix_me")
RECIPES = {"adamw_me": (8, 32), "lion_me": (4, 128), "ademamix_me": (12, 32)}


def bounded_payload(factor_elements, mib):
    sizes = [4 * int(n) for n in factor_elements]
    return min(sum(sizes), max(int(mib * 2**20), max(sizes, default=0)))


def create_me_optimizer(name, params, lr, kwargs):
    """Use the original benchmark backend and group sizes; never silently fall back."""
    import torch
    if name not in BOUNDED_ME or not math.isfinite(lr) or lr <= 0:
        raise ValueError("invalid bounded optimizer recipe or learning rate")
    ps = list(params)
    if name == "adamw_me":
        if (not ps or any(not isinstance(p, torch.nn.Parameter) or p.ndim != 2
                          or p.dtype not in (torch.float32, torch.bfloat16) or p.dtype != ps[0].dtype or p.device != ps[0].device
                          or not p.requires_grad for p in ps)
                or len({id(p) for p in ps}) != len(ps)):
            raise ValueError("AdamW-ME requires distinct homogeneous FP32 or BF16 LoRA matrices")
        cfg = dict(kwargs)
        if cfg.pop("fused", False) is not False or cfg.pop("foreach", True) is not True:
            raise ValueError("AdamW-ME uses non-fused foreach dispatch")
        cfg.setdefault("weight_decay", .01)
        groups, part, size = [], [], 0
        for p in ps:
            cost = p.numel() * 4  # budget FP32 work, even for BF16 factors
            if part and size + cost > 32 * 2**20:
                groups.append({"params": part})
                part, size = [], 0
            part.append(p)
            size += cost
        if part:
            groups.append({"params": part})
        if ps[0].dtype == torch.bfloat16:
            from fizgig.training.bf16_adamw_me import BF16AdamWME
            optimizer = BF16AdamWME(groups, lr=lr, fused=False, foreach=True, **cfg)
        else:
            optimizer = torch.optim.AdamW(groups, lr=lr, fused=False, foreach=True, **cfg)
    else:
        from fizgig.training.adam_bounded_optimizer import create_research_optimizer
        optimizer, _ = create_research_optimizer("research_" + name, ps, lr, kwargs)
    optimizer._fizgig_me_recipe = {"version": 1, "name": name, "budget_mib": RECIPES[name][1]}
    if ps[0].dtype == torch.bfloat16:
        optimizer._fizgig_me_recipe["factor_dtype"] = "bf16"
    return optimizer


def can_park_optimizer_state(optimizer):
    """Slab views must retain their identity across previews and slider rendering."""
    return optimizer is not None and not getattr(optimizer, "_fizgig_packed_storage", False)
