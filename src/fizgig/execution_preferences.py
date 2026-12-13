"""Torch-free launch preference contract, shared by the web UI and CLI.

The compatibility backend is deliberately not admitted to a real run until
the family, cache, kernel and update transaction qualification is complete.
"""
EXECUTION_CHOICES = ("auto", "bf16", "fp16")
PIN_KEY = "__execution_precision"


def normalize_execution_precision(value):
    value = str(value or "auto").strip().lower()
    if value not in EXECUTION_CHOICES:
        raise ValueError(f"Unknown execution precision: {value!r}")
    return value


def pin_execution(values, preference="auto", *, previous=None, resume=False):
    result = dict(values or {})
    # UI drafts cannot choose a private launch identity. Resume a legacy
    # checkpoint with its historic BF16 execution, not the current setting.
    if previous is not None:
        value = previous.get(PIN_KEY, "bf16")
    elif resume:
        value = result.get(PIN_KEY, "bf16")
    else:
        value = preference
    result[PIN_KEY] = normalize_execution_precision(value)
    return result


def require_live_execution(value):
    value = normalize_execution_precision(value)
    if value == "fp16":
        raise RuntimeError("FP16 compatibility is still under qualification on this research branch. "
                           "Use Auto or BF16 for normal training.")
    return value


def execution_cache_directory(cache_directory, image_directory, resolved):
    """Keep legacy BF16 caches in place; isolate FP16 encoder output.

    Pass the resolved precision, never the user's unresolved Auto preference.
    Derive the directory before dataset construction so hold-outs, tag
    variants and auxiliary conditioning inherit the same namespace.
    """
    import os
    if resolved == "bf16":
        return cache_directory
    if resolved != "fp16":
        raise ValueError("Cache identity requires a resolved execution precision")
    root = cache_directory or image_directory
    if not root:
        raise ValueError("FP16 cache identity requires a dataset directory")
    return os.path.join(root, "_fizgig_fp16_v1")


def resume_execution_precision(requested, state_metadata):
    """Resume the actual saved compute mode, not an unresolved preference.

    Legacy checkpoints predate execution selection and used BF16. A forced
    mismatch is an error rather than an automatic precision conversion.
    """
    requested = normalize_execution_precision(requested)
    saved = state_metadata.get("execution_precision", "bf16")
    if saved not in ("bf16", "fp16"):
        raise ValueError("Resume checkpoint has invalid execution precision")
    if requested not in ("auto", saved):
        raise ValueError(f"Resume checkpoint uses {saved.upper()} execution, not {requested.upper()}. "
                         "Restore its execution setting or start from LoRA weights.")
    return saved


def internal_fp16_enabled():
    """Process-local developer opt-in, never a writable user preference."""
    import os
    return os.environ.get("FIZGIG_INTERNAL_FP16", "") == "1"


def launch_execution_args(requested):
    """Shared desktop/queue/cache command construction.

    Only an explicitly opted-in internal process may pass the qualification
    flag. Normal production admission is unchanged.
    """
    requested = normalize_execution_precision(requested)
    if requested == "fp16" and internal_fp16_enabled():
        return ["--execution_precision", "fp16", "--fp16_qualification_run"]
    requested = require_live_execution(requested)
    return [] if requested == "auto" else ["--execution_precision", requested]
