"""Lightweight optimizer defaults, discovery and argument validation.

Keep UI/schema consumers independent of PyTorch. Runtime probing remains opt-in
via the same available_optimizers API; training re-exports these definitions.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import math

# Default Prodigy LoRA kwargs (auto-filled in the UI's Optimizer Args box when prodigy is selected,
# and applied as defaults in create_optimizer unless overridden in Optimizer Args).
PRODIGY_DEFAULT_ARGS = "decouple=True weight_decay=0.01 d_coef=1.0 use_bias_correction=True safeguard_warmup=True"
PRODIGY_PLUS_DEFAULT_ARGS = "d0=1e-5 weight_decay=0.01 use_orthograd=True eps=None"
PRODIGY_PLUS_ONLY_KEYS = tuple("weight_decay_by_lr d_limiter prodigy_steps schedulefree_c split_groups split_groups_mean factored factored_fp32 use_stableadamw use_schedulefree use_speed stochastic_rounding fused_back_pass use_cautious use_grams use_adopt use_orthograd use_focus".split())
PRODIGY_ONLY_KEYS = ("decouple", "d_coef", "use_bias_correction", "safeguard_warmup",
                     "d0", "beta3", "growth_rate", "slice_p", "fsdp_in_use")

# Default Muon LoRA kwargs (RMS-matched to AdamW so standard 1e-4..2e-4 LRs and schedulers apply).
MUON_DEFAULT_ARGS = "adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5"
MUON_ONLY_KEYS = ("adjust_lr_fn", "momentum", "nesterov", "ns_steps", "ns_coefficients")
# PoLoRA's own Optimizer Args (fizgig/training/polora, Apache-2.0). The UI pre-fills magnitude_scale=3; other defaults live in
# the Polora class. ns_steps is shared with Muon, so it is not stripped when switching between the two.
POLORA_ONLY_KEYS = ("magnitude_scale", "curvature_beta", "beta1", "delta", "higham_iters", "compile",
                    "decay_start", "decay_type", "log_norms_every")
# SOAP's (fizgig/training/soap.py, MIT) and LoRA-TSD's (fizgig/training/lora_tsd.py, MIT) own Optimizer Args.
# LoRA-TSD shares momentum and ns_steps with Muon: they're kept for it.
SOAP_ONLY_KEYS = ("shampoo_beta", "precondition_frequency", "max_precond_dim", "merge_dims", "precondition_1d",
                  "normalize_grads", "data_format", "correct_bias")
LORA_TSD_ONLY_KEYS = ("ball_iters", "max_delta_norm", "ridge_eps", "balance", "zero_eps", "log_every",
                      "research_r13", "tangent_lr_scale", "budget", "tangent_clip")
# the Muon keys each pair-wise optimizer reads too (not stripped for it)
_SHARED_MUON_KEYS = {"polaris_me": ("ns_steps",), "polora": ("ns_steps",), "lora_tsd": ("ns_steps", "momentum")}
# PoLoRA's keys LoRA-TSD reads too (not stripped for it): magnitude_scale, pre-filled at 3 for both
SHARED_POLORA_KEYS = {"lora_tsd": ("magnitude_scale",), "polaris_me": POLORA_ONLY_KEYS,
                      "adafactor": ("beta1",)}


def _strip_keys(raw: str, default_str: str, only_keys: tuple[str, ...]) -> str:
    s = (raw or "").strip()
    if not s or s == default_str:
        return ""
    kept, had_special = [], False
    for tok in s.split():
        key = tok.partition("=")[0].strip()
        if key in only_keys:
            had_special = True
        else:
            kept.append(tok)
    if had_special and all(k.partition("=")[0].strip() == "weight_decay" for k in kept):
        return ""
    return " ".join(kept)


def strip_prodigy_args(raw: str) -> str:
    """Remove Prodigy-specific key=value tokens from an Optimizer Args string when switching to
    another optimizer."""
    return _strip_keys(raw, PRODIGY_DEFAULT_ARGS, PRODIGY_ONLY_KEYS)


def strip_muon_args(raw: str, to: str = "") -> str:
    """Drop Muon-only tokens, preserving arguments supported by the selected optimizer."""
    keep = _SHARED_MUON_KEYS.get((to or "").strip().lower(), ())
    return _strip_keys(raw, MUON_DEFAULT_ARGS, tuple(k for k in MUON_ONLY_KEYS if k not in keep))


def strip_polora_args(raw: str, to: str = "") -> str:
    """Remove PoLoRA-specific key=value tokens from an Optimizer Args string when switching to
    another optimizer (`to`: the one it switches to - LoRA-TSD keeps magnitude_scale)."""
    keep = SHARED_POLORA_KEYS.get((to or "").strip().lower(), ())
    return _strip_keys(raw, "", tuple(k for k in POLORA_ONLY_KEYS if k not in keep))


# they never fall back to AdamW (#292)
PURESOAP_DEFAULT_ARGS = "max_precond_dim=512 precondition_frequency=10 weight_decay=0.01"
PURESOAP_DEFAULT_LR = "0.00025"
PURESOAP_MAX_PRECOND = 3072
NEW_OPTIMIZERS = ("prodigy", "prodigyplus", "muon", "muon_me", "automagic4", "polora", "polaris_me", "soap", "puresoap", "lora_tsd", "adamw_me", "lion_me", "ademamix_me", "adamw8bit_me")
PAIR_OPTIMIZERS = ("polora", "polaris_me", "lora_tsd")     # trained as (down, up) pairs: polora_pairs(net), plain LoRA only

# name -> (import to test, one-line description shown in the GUI/CLI help)
# Removed by decision (2026-07-28): prodigy, came, adafactor — the "manage their own LR"
# family. They fight Adaptive LR by design (prodigy wants lr=1.0 as a multiplier, adafactor
# relative_step stores lr=None, came is an Adafactor variant), two of the three needed
# external packages, and both prodigy and adafactor caused real bugs (silent AdamW fallback
# at lr=1.0; TypeError against the adaptive watcher). Exotic optimizers remain available
# via the full module.path.ClassName form.
# Prodigy came back with #292 (@Murf-Code): vendored (fizgig/training/prodigy.py, no package),
# Adaptive LR and the scheduler stand down for it (owns_its_rate), and it never falls back to
# AdamW. Adafactor (#312) and vendored CAME (#416) use the rate they are given.
_CATALOG = {
    "adamw8bit":          ("bitsandbytes", "AdamW, 8-bit state (default — the validated recipe)"),
    "adamw":              (None,           "AdamW, fp32 state, CUDA-fused where available"),
    "adamw_me":           (None, "AdamW-ME — experimental bounded non-fused foreach groups (32 MiB); not a memory improvement over native fused AdamW"),
    "lion_me":            ("bitsandbytes", "Lion-ME — experimental FP32 bounded packed dispatch (128 MiB), LR 0.000025"),
    "ademamix_me":        ("bitsandbytes", "AdEMAMix-ME — experimental FP32 bounded packed dispatch (32 MiB), LR 0.00025"),
    # Back 9 Nov 2026 (#312) at a FIXED rate (relative_step off, the rate is the Learning Rate box), so Adaptive LR
    # and the scheduler drive it like any other: the old bugs came from relative_step's lr=None. Every full
    # fine-tune trains on it by default.
    "adafactor":          ("transformers",  "Adafactor - factored state, far smaller than AdamW's; the fine-tune default"),
    "came":               (None, "CAME — confidence-guided updates with factored state. Uses the Learning Rate box; "
                                   "steps may be larger than AdamW's at the same rate."),
    "pagedadamw8bit":     ("bitsandbytes", "AdamW8bit that pages state to CPU under pressure"),
    "ademamix8bit":       ("bitsandbytes", "AdEMAMix — second slow EMA, aimed at long runs"),
    "pagedademamix8bit":  ("bitsandbytes", "AdEMAMix8bit with CPU paging"),
    "lion8bit":           ("bitsandbytes", "Lion — sign updates; use ~1/10 the AdamW LR"),
    # PoLoRA, vendored (fizgig/training/polora, Apache-2.0): trains each LoRA's down/up pair together.
    # Sets its own step size from the Learning Rate (no scheduler, no Adaptive LR). Chris's runs: 2e-2 with
    # magnitude_scale=2 to 3. Needs a plain LoRA (not LoKR).
    "polora":             (None,           "PoLoRA - trains each down/up pair together, sets its own step size (no scheduler; Adaptive LR and per-image LR move its learning rate, magnitude_scale stays as set). LR 2e-2 with magnitude_scale=3 (pre-filled; 2.5-3 works well at LR 2e-2); its factor sizes are logged every 25 steps (log_norms_every=50 changes that)"),
    # Ostris's Automagic v3, vendored (fizgig/training/automagic3.py, MIT). One learning rate per
    # parameter group, nudged up while update signs hold steady and down while they alternate;
    # the LR given is only its START (1e-6 is its own default). MiniMax H3 LoRA experiment,
    # 17 Sep 2026 — unmeasured against the AdamW recipe until an A/B says otherwise.
    "automagic3":         (None,           "Automagic v3 (Ostris) — sets its own learning rate from the update signs; "
                                            "the LR box is its start, 1e-6 recommended. Experiment"),
    # Automagic v4 (fizgig/training/automagic4.py, MIT): v3 plus a per-weight brake on the most
    # sensitive weights and a rate controller that settles instead of annealing to zero.
    "automagic4":         (None,           "Automagic v4 (Ostris) — like v3, sets its own learning rate, and evens "
                                            "out how hard each weight is pushed; the LR box is its start, 1e-6 "
                                            "recommended"),
    "prodigy":            (None,           "Prodigy — estimates the learning rate itself; the Learning Rate box is "
                                            "locked to 1.0 (a multiplier)"),
    "prodigyplus":        (None, "Prodigy + Schedule-Free — adaptive rate and averaged export weights (experimental)"),
    "muon_me":            (None, "Muon-ME — bounded FP32 momentum Muon; same LR as Muon; 128 MiB scratch estimate"),
    "polaris_me":         (None, "Polaris-ME — bounded PoLoRA execution; LR 2e-2, magnitude_scale=3; 128 MiB scratch estimate"),
    "muon":               (None,           "Muon — orthogonalized momentum, step size matched to AdamW's, so AdamW's "
                                            "learning rates apply"),
    # SOAP, vendored (fizgig/training/soap.py, MIT): Adam in the eigenbasis of Shampoo's preconditioner. A test option
    # for the smaller models' LoRAs (Anima, SDXL) - two preconditioner matrices per weight, refreshed every 10 steps.
    "puresoap":           (None, "PureSOAP — native SOAP with a bounded covariance dimension (512 by default), FP32 or BF16 LoRA factors; start at LR 0.00025"),
    "soap":               (None,           "SOAP - Adam run in Shampoo's eigenbasis; AdamW's learning rates apply. "
                                            "Slower and heavier than AdamW - an experiment for smaller models (Anima, "
                                            "SDXL)"),
    # LoRA-TSD, adapted (fizgig/training/lora_tsd.py, MIT): spectral steepest descent on the rank-r tangent space of
    # each down/up pair. An experiment next to PoLoRA; plain LoRA only. magnitude_scale scales each step and its
    # cap, as PoLoRA's does (pre-filled at 3: at 1 the steps were too small to change the previews much).
    "lora_tsd":           (None,           "LoRA-TSD - trains each down/up pair together by spectral descent on the "
                                            "LoRA's own shape (an experiment next to PoLoRA). LR 5e-3 with "
                                            "magnitude_scale=3 (pre-filled; it makes each step bigger, and the cap "
                                            "on each step's change, max_delta_norm=0.1, grows with it). Adaptive LR "
                                            "and per-image LR move its learning rate"),
}

DEFAULT_OPTIMIZER = "adamw8bit"

# What a full fine-tune can train with (families/ft.py make_optimizer, one optimizer per weight at the fine-tune's
# fixed rate), Adafactor first - the default. The number is the optimizer state per GB of the window's bf16 weights, which
# the fine-tune planner adds to each window (Adafactor's factored state is in every family's measured overhead).
FT_OPTIMIZERS = {"adafactor": 0.0, "adamw8bit": 1.0, "pagedadamw8bit": 1.0, "ademamix8bit": 1.5,
                 "pagedademamix8bit": 1.5, "lion8bit": 0.5, "adamw": 2.0, "cmuon": 1.0}
FT_DEFAULT_OPTIMIZER = "adafactor"


class OptimizerConfigError(ValueError):
    """A user-facing optimizer setting error, before model/optimizer allocation."""


def ft_optimizer(name) -> str:
    """Default only when no optimizer was requested; never substitute an explicit choice."""
    n = str(name or "").strip().lower()
    if not n:
        return FT_DEFAULT_OPTIMIZER
    if n not in FT_OPTIMIZERS:
        raise OptimizerConfigError(
            "Select a supported full fine-tune optimizer: " + ", ".join(FT_OPTIMIZERS) + ".")
    return n


def is_custom_optimizer(name) -> bool:
    """Recognize a dotted class without importing it during preview or preflight."""
    parts = str(name or "").strip().split(".")
    return len(parts) > 1 and all(part.isidentifier() for part in parts)


def builtin_optimizer_args(name, raw) -> str:
    """Strip legacy built-in preset tokens; never apply the allowlist to a custom class."""
    key, s = str(name or DEFAULT_OPTIMIZER).strip().lower(), str(raw or "").strip()
    # Legacy preset migration may remove known foreign keys, but must not
    # hide malformed or duplicate arguments before form/launch validation.
    try:
        parse_optimizer_args(s)
    except ValueError:
        return s
    if (key not in _CATALOG and key != "adamw8bit_me") or key == "puresoap":
        return s
    if key == "prodigyplus":
        s = _strip_keys(s, PRODIGY_DEFAULT_ARGS, ("decouple", "safeguard_warmup", "growth_rate", "slice_p", "fsdp_in_use"))
    else:
        s = _strip_keys(s, PRODIGY_PLUS_DEFAULT_ARGS, PRODIGY_PLUS_ONLY_KEYS)
        if key != "prodigy":
            s = strip_prodigy_args(s)
    if key not in ("muon", "muon_me"):
        s = strip_muon_args(s, key)
    if key not in ("polora", "polaris_me"):
        s = strip_polora_args(s, key)
    for owner, keys in (("soap", SOAP_ONLY_KEYS), ("lora_tsd", LORA_TSD_ONLY_KEYS)):
        if key != owner:
            s = _strip_keys(s, "", keys)
    if key not in ("muon_me", "polaris_me"):
        s = _strip_keys(s, "", ("chunk_memory_mib",))
    if key != "muon_me":
        s = _strip_keys(s, "", ("auto_memory_budget", "memory_reserve_mib", "memory_growth_steps"))
    return s


# Static keyword checks for the built-in and pinned dependency APIs. Value, device
# and package validation still happen in the actual optimizer constructor.
_ADAMW_ARGS = frozenset("betas eps weight_decay amsgrad foreach maximize capturable differentiable fused".split())
_BNB_ADAMW_ARGS = frozenset("betas eps weight_decay amsgrad optim_bits args min_8bit_size".split())
_BNB_MIX_ARGS = frozenset("betas alpha t_alpha t_beta3 eps weight_decay min_8bit_size".split())
_MUON_ARGS = frozenset(("weight_decay", "eps", *MUON_ONLY_KEYS))
_AUTOMAGIC_ARGS = frozenset("min_lr max_lr beta2 eps clip_threshold weight_decay polarity_history fused".split())
_FIXED_OPTIMIZER_ARGS = {
    "adamw": _ADAMW_ARGS,
    "adamw_me": _ADAMW_ARGS,
    "adamw8bit": _BNB_ADAMW_ARGS | {"is_paged"},
    "adamw8bit_me": _BNB_ADAMW_ARGS | {"is_paged"},  # historical spelling
    "pagedadamw8bit": _BNB_ADAMW_ARGS,
    "ademamix8bit": _BNB_MIX_ARGS | {"is_paged"},
    "pagedademamix8bit": _BNB_MIX_ARGS,
    "lion8bit": frozenset("betas weight_decay args min_8bit_size is_paged".split()),
    "lion_me": frozenset(("betas", "weight_decay")),
    "ademamix_me": frozenset(("betas", "alpha", "eps", "weight_decay")),
    "adafactor": frozenset("eps clip_threshold decay_rate beta1 weight_decay scale_parameter relative_step warmup_init".split()),
    "came": frozenset(("eps", "clip_threshold", "betas", "weight_decay")),
    "muon": _MUON_ARGS,
    "muon_me": _MUON_ARGS | {"chunk_memory_mib", "auto_memory_budget", "memory_reserve_mib", "memory_growth_steps"},
    "prodigy": frozenset(("betas", "eps", "weight_decay", *PRODIGY_ONLY_KEYS)),
    "prodigyplus": frozenset(("betas", "eps", "weight_decay", "d0", "d_coef", "beta3", "use_bias_correction", *PRODIGY_PLUS_ONLY_KEYS)),
    "soap": frozenset(("betas", "eps", "weight_decay", *SOAP_ONLY_KEYS)),
    "automagic3": _AUTOMAGIC_ARGS,
    "automagic4": _AUTOMAGIC_ARGS | {"sensitivity_quantile", "step_target"},
    "polora": frozenset(("epsilon", "ns_steps", *POLORA_ONLY_KEYS)),
    "polaris_me": frozenset(("epsilon", "ns_steps", "chunk_memory_mib", "trial_lr", "trial_momentum", "trial_abd", *POLORA_ONLY_KEYS)),
    "lora_tsd": frozenset("momentum ball_iters ns_steps max_delta_norm ridge_eps balance zero_eps magnitude_scale log_every research_r13".split()),
}
_FIXED_OPTIMIZER_ARGS["lora_tsd_compact"] = _FIXED_OPTIMIZER_ARGS["lora_tsd"] | frozenset(
    "tangent_lr_scale budget tangent_clip polar polar_rank_tau tangent_decay tangent_horizon tangent_floor budget_min budget_beta budget_fast_beta "
    "budget_max tangent_hysteresis momentum_transport warm_metric tangent_diagnostics budget_power".split())


_CAME_NO_LR = object()


def validate_came_args(values, *, lr=_CAME_NO_LR):
    """CAME's safe fixed-rate recipe; usable in Torch-free preflight."""
    def finite(v, label, *, minimum, maximum=None, strictly=False):
        try:
            valid = type(v) in (float, int) and math.isfinite(v)
        except OverflowError:
            valid = False
        if (not valid or (v <= minimum if strictly else v < minimum)
                or (maximum is not None and v >= maximum)):
            raise OptimizerConfigError(f"CAME {label} is out of range.")

    if lr is not _CAME_NO_LR:
        finite(lr, "learning rate", minimum=0., strictly=True)
    eps = values.get("eps", (1e-30, 1e-16))
    betas = values.get("betas", (.9, .999, .9999))
    if not isinstance(eps, (tuple, list)) or len(eps) != 2:
        raise OptimizerConfigError("CAME eps must contain two positive values.")
    if not isinstance(betas, (tuple, list)) or len(betas) != 3:
        raise OptimizerConfigError("CAME betas must contain three values in [0, 1).")
    for v in eps:
        finite(v, "epsilon", minimum=0., strictly=True)
    for v in betas:
        finite(v, "beta", minimum=0., maximum=1.)
    # Flush-to-zero on some backends would otherwise break a new all-zero gradient.
    if any(e * (1 - b) < 2.0 ** -126 for e, b in zip(eps, betas[1:])):
        raise OptimizerConfigError("CAME eps is too small for its FP32 moments with these betas.")
    finite(values.get("clip_threshold", 1.), "clip threshold", minimum=0., strictly=True)
    finite(values.get("weight_decay", 0.), "weight decay", minimum=0.)


def validate_prodigy_plus_args(args):
    """This named recipe always uses schedule-free averaging and ordinary step()."""
    if args.get("use_schedulefree", True) is not True or args.get("fused_back_pass", False) is not False:
        raise OptimizerConfigError("Prodigy + Schedule-Free requires use_schedulefree=True and fused_back_pass=False.")
    betas = args.get("betas", (.9, .99))
    if not isinstance(betas, (list, tuple)) or len(betas) != 2 or any(
            type(b) not in (int, float) or not math.isfinite(b) or not 0 < b < 1 for b in betas):
        raise OptimizerConfigError("Prodigy + Schedule-Free betas must contain two numbers strictly between 0 and 1.")


def lora_optimizer_problem(name, raw) -> str:
    """Return an early, dependency-free form/queue diagnostic; custom kwargs pass through."""
    selected = str(name or DEFAULT_OPTIMIZER).strip()
    key = selected.lower()
    if key not in _CATALOG and key != "adamw8bit_me" and not is_custom_optimizer(selected):
        return "Unknown optimizer. Choose a listed optimizer or give the full module.path.ClassName."
    try:
        if key == "puresoap":
            puresoap_kwargs(str(raw or ""))
            return ""
        arguments = parse_optimizer_args(builtin_optimizer_args(selected, raw))
    except ValueError as exc:
        return f"Optimizer Args: {exc}"
    if key == "lora_tsd" and arguments.get("research_r13") not in (None, "compact"):
        return "Optimizer Args: the only supported research_r13 variant is compact (Vesper-ME)."
    # params and lr are always supplied by Fizgig.
    allowed = _FIXED_OPTIMIZER_ARGS.get(
        "lora_tsd_compact" if key == "lora_tsd" and arguments.get("research_r13") == "compact" else key)
    unsupported = set(arguments) & {"params", "lr"}
    if allowed is not None:
        unsupported |= set(arguments) - allowed
    if unsupported:
        return f"Unsupported Optimizer Args for {selected}: " + ", ".join(sorted(unsupported)) + "."
    if key == "prodigyplus":
        try:
            validate_prodigy_plus_args(arguments)
        except OptimizerConfigError as exc:
            return str(exc)
    if key == "came":
        try:
            validate_came_args(arguments)
        except OptimizerConfigError as exc:
            return str(exc)
    return ""


def available_optimizers(*, probe: bool = True) -> list[str]:
    """Catalog entries with their backing package available.

    UI discovery uses probe=False: check installation without loading optional
    native libraries (notably bitsandbytes' ROCm runtime) merely to draw a combo.
    Actual optimizer construction still imports and validates its implementation.
    """
    out = []
    for name, (module, _desc) in _CATALOG.items():
        if module is None:
            out.append(name)
            continue
        try:
            if probe:
                importlib.import_module(module)
            elif importlib.util.find_spec(module) is None:
                continue
            out.append(name)
        except Exception:
            pass
    return out


def describe(name: str) -> str:
    key = name.lower()
    if key == "adamw8bit_me":  # legacy saved runs only; not a selectable optimizer
        key = "adamw8bit"
    return _CATALOG.get(key, (None, "custom optimizer"))[1]


def parse_optimizer_args(raw: str) -> dict:
    """`"weight_decay=0.01 betas=0.9,0.99"` -> `{"weight_decay": 0.01, "betas": (0.9, 0.99)}`.

    Values go through `ast.literal_eval`, so tuples, bools and None all survive; anything that
    isn't a literal is kept as a plain string rather than being executed.
    """
    kwargs = {}
    for tok in (raw or "").split():
        if "=" not in tok:
            raise ValueError(f"optimizer arg {tok!r} is not key=value")
        key, value = tok.split("=", 1)
        if not key.isidentifier() or not value:
            raise ValueError(f"optimizer arg {tok!r} is not a complete key=value")
        if key in kwargs:
            raise ValueError(f"duplicate optimizer arg {key!r}; give it once")
        if value.lower() in ("true", "false"):
            kwargs[key] = value.lower() == "true"
            continue
        try:
            kwargs[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            kwargs[key] = value
    return kwargs


def puresoap_kwargs(raw: str = "") -> dict:
    """The public bounded recipe: no silent stripping or unrestricted fallback."""
    args = parse_optimizer_args(raw)
    defaults = parse_optimizer_args(PURESOAP_DEFAULT_ARGS)
    extra = set(args) - set(defaults)
    if extra:
        raise ValueError("PureSOAP accepts only max_precond_dim, precondition_frequency and weight_decay; "
                         "unsupported: " + ", ".join(sorted(extra)))
    args = {**defaults, **args}
    cap, freq, decay = (args[k] for k in ("max_precond_dim", "precondition_frequency", "weight_decay"))
    if type(cap) is not int or not 1 <= cap <= PURESOAP_MAX_PRECOND:
        raise ValueError(f"PureSOAP max_precond_dim must be an integer from 1 to {PURESOAP_MAX_PRECOND}")
    if type(freq) is not int or freq < 1:
        raise ValueError("PureSOAP precondition_frequency must be a positive integer")
    if type(decay) not in (float, int) or not math.isfinite(decay) or decay < 0:
        raise ValueError("PureSOAP weight_decay must be finite and nonnegative")
    args["weight_decay"] = float(decay)
    return args
