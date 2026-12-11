"""Portable, explicitly scoped workload references.

Device-wide peaks from a source GPU are not process allocations and cannot
be added to the destination's existing device use. A nominal recipe without
a base hash, resolved runtime or exact bucket geometry is advisory only.
No profile here authorizes a lower launch budget or changes Auto placement.
"""
import math

from fizgig.training.optimizer_metadata import puresoap_kwargs


# User-supplied Windows RTX 4070 Ti training telemetry, 2026-12-08.
# Do not store personal paths, prompts, dataset identities or run IDs.
ANIMA_BF16_12 = {
    "id": "anima-bf16-swap12-r32-puresoap1536-b3-20261208",
    "source_gpu": "RTX 4070 Ti",
    "source_platform": "Windows",
    "source_card_gib": 11.99,
    "source_device_peak_gib": 10.50,
    "source_reserved_peak_gib": 7.303,
    "source_allocated_peak_gib": 6.407,
    "timed_steps": 592,
    "source_step_ms": 5425.7,
    "family": "anima",
    "precision": "bf16",
    "requested_swap": 12,
    "rank": 32,
    "alpha": 32,
    "nominal_mp": 1.0,
    "nominal_square_mp": 0.984064,
    "batch": 3,
    "accumulation": 1,
    "optimizer": "puresoap",
    "optimizer_args": {"max_precond_dim": 1536, "precondition_frequency": 10, "weight_decay": .01},
    "ema": .98,
    "compile_request": "auto",
    "preview_mp": 1.048576,
    "scope": "similar_requested_recipe",
    "effective_swap_verified": False,
    "exact_bucket_geometry_verified": False,
    "base_identity_verified": False,
    "resolved_runtime_verified": False,
}
PROFILES = (ANIMA_BF16_12,)


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _equal_number(value, expected):
    n = _number(value)
    return n is not None and math.isclose(n, expected, rel_tol=0., abs_tol=1e-8)


def reference(family, precision, swap, run, megapixels, pictures, *, previews, card_gb, free_gb, margin_gb):
    """Return a source measurement and a destination allocator-only comparison.

    Match explicitly selected placement and a comparable nominal recipe only.
    The source did not include exact cached shapes or resolved runtime. Neither
    a positive nor negative headroom here establishes a destination fit.
    Missing free-memory telemetry produces no destination comparison.
    """
    if not run.get("portable_reference_ordinary") or run.get("auto_batch"):
        return None
    if any(run.get(k) for k in ("global_replay", "selective_global_replay", "training_adapter",
                                "context_lora_path", "train_blocks", "finetune")):
        return None
    if str(run.get("network_type") or "").lower() != "lora" or not previews:
        return None
    if str(run.get("gradient_checkpointing") or "auto").lower() != "auto":
        return None  # no measured explicit checkpointing override
    for profile in PROFILES:
        if (family != profile["family"] or precision != profile["precision"]
                or swap != profile["requested_swap"] or pictures != profile["batch"]
                or not _equal_number(run.get("network_dim"), profile["rank"])
                or not _equal_number(run.get("network_alpha"), profile["alpha"])
                or not _equal_number(run.get("gradient_accumulation_steps"), profile["accumulation"])
                or not _equal_number(run.get("ema_decay"), profile["ema"])
                or not _equal_number(run.get("preview_mp"), profile["preview_mp"])
                or str(run.get("optimizer_type") or "").strip().lower() != profile["optimizer"]
                or str(run.get("compile_blocks") or "").lower() != profile["compile_request"]
                or not any(_equal_number(megapixels, profile[k]) for k in ("nominal_mp", "nominal_square_mp"))):
            continue
        try:
            if puresoap_kwargs(run.get("optimizer_args") or "") != profile["optimizer_args"]:
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        result = {**profile, "optimizer_args": dict(profile["optimizer_args"]),
                  "advisory_only": True,
                  "target_allocator_reference_gib": profile["source_reserved_peak_gib"],
                  "target_allocator_headroom_gib": None,
                  "target_allocator_plus_existing_gib": None}
        card, free, margin = map(_number, (card_gb, free_gb, margin_gb))
        if card is not None and free is not None and margin is not None and 0 <= free <= card and card > 0 and margin >= 0:
            result["target_allocator_headroom_gib"] = free - margin - profile["source_reserved_peak_gib"]
            result["target_allocator_plus_existing_gib"] = card - free + profile["source_reserved_peak_gib"]
        return result
    return None
