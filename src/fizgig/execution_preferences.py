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
