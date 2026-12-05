"""Optimizer selection, shared by the trainers.

Krea 2 hardcoded `bnb.optim.AdamW8bit` — a good default, but the only choice, which is the one
place the community comparison against OneTrainer (~40 optimizers) landed a fair hit.

Two things matter for a LoRA and pull against the "more optimizers is better" instinct:

* **Optimizer state is tiny here.** Krea 2 trains 264 small factors, so AdamW's two moments cost
  ~tens of MB against a 13-19 GB base. Choosing an 8-bit or factored optimizer to save memory is
  nearly pointless — the base dominates. What the choice actually buys is *update behaviour*.
* **Learning rates are not comparable across families.** Lion's update is a sign, so it wants
  roughly a tenth of AdamW's LR. Handing someone a dropdown without saying that is how you
  produce a fried LoRA and a bug report, so `create_optimizer` warns loudly on the record when
  the LR looks wrong for the family. Prodigy estimates the rate itself (`d`) and takes `lr=1.0` as a
  multiplier; Muon with `adjust_lr_fn=match_rms_adamw` matches AdamW's step size, so AdamW's rates
  apply. (CAME stays out; see the note above _CATALOG.)

Free-form `module.path.ClassName` is accepted too, so a user who pip-installs something exotic
does not need a Fizgig release to use it.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import math

import torch

logger = logging.getLogger(__name__)

# Default Prodigy LoRA kwargs (auto-filled in the UI's Optimizer Args box when prodigy is selected,
# and applied as defaults in create_optimizer unless overridden in Optimizer Args).
PRODIGY_DEFAULT_ARGS = "decouple=True weight_decay=0.01 d_coef=1.0 use_bias_correction=True safeguard_warmup=True"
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


def strip_muon_args(raw: str) -> str:
    """Remove Muon-specific key=value tokens from an Optimizer Args string when switching to
    another optimizer."""
    return _strip_keys(raw, MUON_DEFAULT_ARGS, MUON_ONLY_KEYS)


def strip_polora_args(raw: str, to: str = "") -> str:
    """Remove PoLoRA-specific key=value tokens from an Optimizer Args string when switching to
    another optimizer (`to`: the one it switches to - LoRA-TSD keeps magnitude_scale)."""
    keep = SHARED_POLORA_KEYS.get((to or "").strip().lower(), ())
    return _strip_keys(raw, "", tuple(k for k in POLORA_ONLY_KEYS if k not in keep))


# they never fall back to AdamW (#292)
PURESOAP_DEFAULT_ARGS = "max_precond_dim=512 precondition_frequency=10 weight_decay=0.01"
PURESOAP_DEFAULT_LR = "0.00025"
PURESOAP_MAX_PRECOND = 3072
NEW_OPTIMIZERS = ("prodigy", "muon", "muon_me", "automagic4", "polora", "polaris_me", "soap", "puresoap", "lora_tsd", "adamw_me", "lion_me", "ademamix_me", "adamw8bit_me")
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
# AdamW. CAME stays out; Adafactor came back at a fixed rate (#312, see its entry).
_CATALOG = {
    "adamw8bit":          ("bitsandbytes", "AdamW, 8-bit state (default — the validated recipe)"),
    "adamw":              (None,           "AdamW, fp32 state, CUDA-fused where available"),
    "adamw_me":           (None, "AdamW-ME — experimental bounded non-fused foreach groups (32 MiB); not a memory improvement over native fused AdamW"),
    "adamw8bit_me":       ("bitsandbytes", "AdamW8bit-ME — explicit native AdamW8bit alias, identical execution and state"),
    "lion_me":            ("bitsandbytes", "Lion-ME — experimental FP32 bounded packed dispatch (128 MiB), LR 0.000025"),
    "ademamix_me":        ("bitsandbytes", "AdEMAMix-ME — experimental FP32 bounded packed dispatch (32 MiB), LR 0.00025"),
    # Back 9 Nov 2026 (#312) at a FIXED rate (relative_step off, the rate is the Learning Rate box), so Adaptive LR
    # and the scheduler drive it like any other: the old bugs came from relative_step's lr=None. Every full
    # fine-tune trains on it by default.
    "adafactor":          ("transformers",  "Adafactor - factored state, far smaller than AdamW's; the fine-tune default"),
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
    "muon_me":            (None, "Muon-ME — bounded FP32 momentum Muon; same LR as Muon; 128 MiB scratch estimate"),
    "polaris_me":         (None, "Polaris-ME — bounded PoLoRA execution; LR 2e-2, magnitude_scale=3; 128 MiB scratch estimate"),
    "muon":               (None,           "Muon — orthogonalized momentum, step size matched to AdamW's, so AdamW's "
                                            "learning rates apply"),
    # SOAP, vendored (fizgig/training/soap.py, MIT): Adam in the eigenbasis of Shampoo's preconditioner. A test option
    # for the smaller models' LoRAs (Anima, SDXL) - two preconditioner matrices per weight, refreshed every 10 steps.
    "puresoap":           (None, "PureSOAP — native SOAP with a bounded covariance dimension (512 by default), FP32 LoRA factors; start at LR 0.00025"),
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
# fixed rate), Adafactor first - the default. Muon, Prodigy and Automagic are LoRA optimizers: a fine-tune given one
# trains with Adafactor and says so. The number is the optimizer state per GB of the window's bf16 weights, which
# the fine-tune planner adds to each window (Adafactor's factored state is in every family's measured overhead).
FT_OPTIMIZERS = {"adafactor": 0.0, "adamw8bit": 1.0, "pagedadamw8bit": 1.0, "ademamix8bit": 1.5,
                 "pagedademamix8bit": 1.5, "lion8bit": 0.5, "adamw": 2.0, "cmuon": 1.0}
FT_DEFAULT_OPTIMIZER = "adafactor"


def ft_optimizer(name) -> str:
    """The optimizer a fine-tune runs for this choice: itself when a fine-tune can use it, else Adafactor."""
    n = str(name or "").strip().lower()
    return n if n in FT_OPTIMIZERS else FT_DEFAULT_OPTIMIZER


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


def optimizer_lr(optimizer) -> float:
    """The rate the optimizer is actually applying: Automagic v3 keeps it in its state (the
    group's "lr" is only the start); Prodigy applies d x lr; everyone else keeps it on the group."""
    if optimizer is None:
        return 0.0
    if optimizer.__class__.__name__ == "Prodigy":
        g = optimizer.param_groups[0]
        return float(g["lr"]) * float(g.get("d", 1.0))
    fn = getattr(optimizer, "get_avg_learning_rate", None)
    if callable(fn):
        try:
            return float(fn())
        except Exception:
            pass
    g = optimizer.param_groups[0]
    if "d" in g:
        return float(g["lr"]) * float(g["d"])
    return float(g["lr"])


# Krea 2's LoRA covers 264 Linears whose families converge at very different speeds. An
# optimizer that keeps one rate per param GROUP (Automagic v3) finds a compromise nobody wants
# when handed all of them as one group — and txtfusion is measured to be under-trained by our
# recipe, so it is exactly the minority that gets outvoted. These patterns split the network
# into families, each of which then finds its own rate.
KREA2_LORA_FAMILIES = (
    ("txtfusion", ("txtfusion",)),                  # layerwise + refiner blocks + the projector
    ("attn",      ("_attn_",)),                     # wq/wk/wv/wo/gate on the 28 stream blocks
    ("mlp",       ("_mlp_",)),                      # up/gate/down on the same blocks
)
KREA2_LORA_FAMILY_OTHER = "io"                      # first/last, tmlp, tproj, txtmlp — 7 singletons


def family_of(lora_name: str) -> str:
    """Which Krea 2 family a LoRA module belongs to. txtfusion wins over attn/mlp because its
    own blocks carry attn_/mlp_ names too."""
    n = str(lora_name or "")
    for fam, needles in KREA2_LORA_FAMILIES:
        if any(x in n for x in needles):
            return fam
    return KREA2_LORA_FAMILY_OTHER


def family_param_groups(network, lr: float):
    """-> ([{"params": [...], "lr": lr, "family": name}, ...], {name: n_modules}) or (None, {})
    when the network exposes no named modules (then the caller keeps its flat list)."""
    loras = list(getattr(network, "unet_loras", None) or [])
    if not loras:
        return None, {}
    buckets, counts = {}, {}
    for mod in loras:
        fam = family_of(getattr(mod, "lora_name", ""))
        ps = [p for p in mod.parameters() if p.requires_grad]
        if not ps:
            continue
        buckets.setdefault(fam, []).extend(ps)
        counts[fam] = counts.get(fam, 0) + 1
    if len(buckets) < 2:
        return None, {}
    order = [f for f, _ in KREA2_LORA_FAMILIES] + [KREA2_LORA_FAMILY_OTHER]
    groups = [{"params": buckets[f], "lr": float(lr), "family": f} for f in order if f in buckets]
    return groups, counts


def group_rates(optimizer) -> str:
    """"attn 1.8e-04  mlp 2.4e-04  …" — the per-group rates for a log line, or "" when the
    optimizer keeps one rate."""
    fn = getattr(optimizer, "get_learning_rates", None)
    if not callable(fn) or optimizer is None or len(optimizer.param_groups) < 2:
        return ""
    try:
        rates = fn()
    except Exception:
        return ""
    brakes = automagic4_brakes(optimizer)          # Automagic v4: each group's working rate (rate x mean brake)
    if brakes:
        rates = [r * b for r, (b, _s) in zip(rates, brakes)]
    return "  ".join(f"{g.get('family', i)} {r:.2e}"
                     for i, (g, r) in enumerate(zip(optimizer.param_groups, rates)))


@torch.no_grad()
def automagic4_brakes(optimizer):
    """Automagic v4's brake per param group, read from its state after the last step: [(mean balance, share of
    weights braked), ...], or None for another optimizer. v4 sits at its rate (usually its cap) and multiplies each
    weight's step by balance = min(1, reference / sensitivity), sensitivity = sqrt(bias-corrected second moment)
    (automagic4.py _update_param, recomputed here from the same state so the vendored file stays upstream's). The
    weights' real movement is the rate times the balance, so the rate alone reads as a flat line at the cap (#349,
    #353). Element-weighted; a param with no reference yet (the measuring first step) counts as unbraked. One GPU sync
    per call: the caller reads it now and then, not every step."""
    if optimizer is None or optimizer.__class__.__name__ != "Automagic4":
        return None
    out = []
    for group in optimizer.param_groups:
        sums, counts = [], []          # per param: (sum of balance, number braked) as GPU scalars, read once below
        unbraked = n = 0
        for p in group["params"]:
            st = optimizer.state.get(p)
            if not st or "step" not in st:
                continue
            n += p.numel()
            ref = st.get("sens_ref")
            if ref is None:
                unbraked += p.numel()
                continue
            bias = 1.0 - group["beta2"] ** int(st["step"])
            if p.dim() >= 2:
                inv = optimizer._approx_sq_grad(st["exp_avg_sq_row"].float(), st["exp_avg_sq_col"].float())
            else:
                inv = (st["exp_avg_sq"].float() + group["eps"]).rsqrt()
            bal = inv.mul_(ref.float() * math.sqrt(bias)).clamp_(max=1.0)
            sums.append(bal.sum().double() if not sums else bal.sum().double().to(sums[0].device))
            counts.append((bal < 1.0).sum().double().to(sums[0].device))
            del bal, inv
        if not n:
            out.append((1.0, 0.0))
            continue
        bsum = float(torch.stack(sums).sum()) if sums else 0.0
        braked = float(torch.stack(counts).sum()) if counts else 0.0
        out.append(((bsum + unbraked) / n, braked / n))
    return out


def shown_lr(optimizer) -> float:
    """The rate to show (the run card, the loss chart's rate line, the epoch log): optimizer_lr, except Automagic v4,
    whose working rate is each group's rate times its mean brake (automagic4_brakes), averaged over the groups."""
    brakes = automagic4_brakes(optimizer)
    if not brakes:
        return optimizer_lr(optimizer)
    try:
        rates = optimizer.get_learning_rates()
    except Exception:
        return optimizer_lr(optimizer)
    return sum(r * b for r, (b, _s) in zip(rates, brakes)) / max(1, len(rates))


def automagic4_detail(optimizer) -> str:
    """For the epoch log: "rate 2.50e-04 x mean brake 0.41, 63% of weights braked", or "" for another optimizer."""
    brakes = automagic4_brakes(optimizer)
    if not brakes:
        return ""
    try:
        rates = optimizer.get_learning_rates()
    except Exception:
        return ""
    k = max(1, len(rates))
    return (f"rate {sum(rates) / k:.2e} x mean brake {sum(b for b, _s in brakes) / k:.2f}, "
            f"{100 * sum(s for _b, s in brakes) / k:.0f}% of weights braked")


def owns_its_rate(optimizer) -> bool:
    """True for an optimizer that sets its own learning rate (Automagic v3, Prodigy, PoLoRA): schedulers and
    adaptive watchers that write the group rate have no effect on it and should stand down."""
    if optimizer is None:
        return False
    if optimizer.__class__.__name__ in ("Automagic3", "Automagic4", "Prodigy", "Polora"):
        return True
    groups = getattr(optimizer, "param_groups", None)
    return bool(groups and isinstance(groups[0], dict) and "d" in groups[0])


def describe(name: str) -> str:
    return _CATALOG.get(name.lower(), (None, "custom optimizer"))[1]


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


def _bnb(cls_name: str):
    import bitsandbytes as bnb
    return getattr(bnb.optim, cls_name)


def _warn_lr(name: str, lr: float) -> None:
    """A wrong-family LR is silent at step 1 and obvious only hours later. Say it now."""
    if name == "lion8bit" and lr > 5e-5:
        logger.warning("[optimizer] Lion applies the SIGN of the update, so it needs roughly a "
                       "TENTH of an AdamW LR. %.2e will likely overbake — try %.2e.", lr, lr / 10)
    elif name == "prodigy":
        if lr < 0.5:
            logger.warning("[optimizer] Prodigy estimates the rate itself and takes lr=1.0 as a multiplier; "
                           "at %.2e it will barely train.", lr)
    elif name == "automagic4" and lr > 1e-3:
        logger.warning("[optimizer] Automagic v4 starts at the LR you give and finds its own rate — "
                       "%.2e is a high start (its default is 1e-6); the controller will walk it down, "
                       "but the first steps run at %.2e.", lr, lr)
    elif name == "automagic3" and lr > 1e-3:
        logger.warning("[optimizer] Automagic v3 starts at the LR you give and finds its own rate — "
                       "%.2e is a high start (its default is 1e-6); the controller will walk it down, "
                       "but the first steps run at %.2e.", lr, lr)
    elif (name == "prodigy" or "prodigy" in name) and lr < 0.5:
        logger.warning("[optimizer] Prodigy estimates the LR itself and expects lr=1.0 as a "
                       "multiplier. At %.2e it will barely train.", lr)
    elif name in ("polora", "polaris_me", "lora_tsd"):
        pass                             # scales each step by the factors' size: 2e-2 is a normal LR for it
    elif name not in ("lion8bit", "prodigy") and "prodigy" not in name and lr > 1e-2:
        logger.warning("[optimizer] LR %.2e is very high for %s.", lr, name)



def polora_pairs(net) -> list:
    """(down, up) weight pairs for PoLoRA, matched by module name: FamilyLoRA's trainable adapter is
    nn.Sequential(down, up) under each wrapped Linear; a classic LoRANetwork has .lora_down / .lora_up.
    Frozen pairs are left out. Raises a plain ValueError when the network has none (a LoKR run, say)."""
    pairs = []
    wrapped = getattr(net, "wrapped", None)
    if isinstance(wrapped, dict):
        from fizgig.families.lora import TRAINABLE
        for name, w in wrapped.items():
            ad = w.adapters[TRAINABLE] if TRAINABLE in w.adapters else None
            if isinstance(ad, torch.nn.Sequential) and len(ad) == 2 and all(hasattr(m, "weight") for m in ad):
                pairs.append((name, ad[0].weight, ad[1].weight))
    else:
        for lora in list(getattr(net, "text_encoder_loras", None) or []) + list(getattr(net, "unet_loras", None) or []):
            down, up = getattr(lora, "lora_down", None), getattr(lora, "lora_up", None)
            name = getattr(lora, "lora_name", "?")
            if isinstance(down, torch.nn.ModuleList) and isinstance(up, torch.nn.ModuleList):
                pairs += [(f"{name}.{i}", d.weight, u.weight) for i, (d, u) in enumerate(zip(down, up))]
            elif hasattr(down, "weight") and hasattr(up, "weight"):
                pairs.append((name, down.weight, up.weight))
    pairs = [(a, b) for _, a, b in pairs if a.requires_grad and b.requires_grad]
    if not pairs:
        raise ValueError("PoLoRA and LoRA-TSD need a plain LoRA (down/up pairs) and this network has none to train - "
                         "pick Network Type LoRA, or another optimizer")
    return pairs


def create_optimizer(name: str, params, lr: float, args_str: str = "",
                     eps_floor_8bit: bool = False) -> tuple:
    """Build an optimizer. Returns `(optimizer, label)`; the label goes into LoRA metadata.

    Falls back to plain AdamW if the requested one cannot be constructed — a training run should
    not die at minute one over a dropdown, but the substitution is logged as a warning, never
    silently. Prodigy, Muon, Automagic v4 and PoLoRA never fall back: they raise instead (Prodigy's lr=1.0 on
    AdamW would wreck the run).

    `eps_floor_8bit` raises the 8-bit Adam family's eps to 1e-6. OFF by default: it is a
    MiniMax H3 workaround and every other family keeps the library default. See the note below.
    """
    name = (name or DEFAULT_OPTIMIZER).strip()
    if name.lower() == "puresoap":
        from fizgig.training.soap import SOAP
        recipe = puresoap_kwargs(args_str)
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("PureSOAP learning rate must be finite and positive")
        opt = SOAP(list(params), lr=lr, **recipe)
        opt.enable_puresoap()
        label = "PureSOAP(" + " ".join(f"{k}={v}" for k, v in recipe.items()) + ")"
        logger.info("optimizer: %s — %s", label, describe("puresoap"))
        return opt, label
    if name.lower() not in ("muon", "muon_me", "prodigy") and (args_str or "").strip() in (MUON_DEFAULT_ARGS, PRODIGY_DEFAULT_ARGS):
        # Muon's / Prodigy's own default args left over from a preset (every picture preset is on Muon): they'd make
        # this optimizer fail to build and fall back to plain AdamW - they don't belong to it, so they're dropped
        logger.info("[optimizer] %s: ignoring the Optimizer Args left from Muon / Prodigy (%s)", name, args_str.strip())
        args_str = ""
    kwargs = parse_optimizer_args(args_str)
    key = name.lower()
    is_prodigy = key == "prodigy" or key.endswith(".prodigy")
    is_muon = key in ("muon", "muon_me") or key.endswith(".muon")
    if is_prodigy and lr < 0.1:
        logger.info("[optimizer] Prodigy expects lr=1.0 as a multiplier (got %.2e) — using lr=1.0", lr)
        lr = 1.0
    _warn_lr(key, lr)

    if not is_prodigy:
        for k in PRODIGY_ONLY_KEYS:
            kwargs.pop(k, None)
    if not is_muon:
        for k in MUON_ONLY_KEYS:
            if k not in _SHARED_MUON_KEYS.get(key, ()):     # PoLoRA / LoRA-TSD read their own ns_steps (momentum)
                kwargs.pop(k, None)
    for own, keys in (("polora", POLORA_ONLY_KEYS), ("soap", SOAP_ONLY_KEYS), ("lora_tsd", LORA_TSD_ONLY_KEYS)):
        if key != own:
            for k in keys:
                if k not in SHARED_POLORA_KEYS.get(key, ()):    # LoRA-TSD reads PoLoRA's magnitude_scale too
                    kwargs.pop(k, None)

    if key not in ("muon_me", "polaris_me"):
        kwargs.pop("chunk_memory_mib", None)
    if key != "muon_me":
        for k in ("auto_memory_budget", "memory_reserve_mib", "memory_growth_steps"):
            kwargs.pop(k, None)

    if eps_floor_8bit and "8bit" in key and "lion" not in key:
        kwargs.setdefault("eps", 1e-6)

    params_list = list(params)
    try:
        if key in ("adamw_me", "lion_me", "ademamix_me"):
            from fizgig.training.optimizer_me import create_me_optimizer
            opt = create_me_optimizer(key, params_list, lr, kwargs)
        elif key in ("adamw8bit", "adamw8bit_me"):
            opt = _bnb("AdamW8bit")(params_list, lr=lr, **kwargs)
        elif key == "pagedadamw8bit":
            opt = _bnb("PagedAdamW8bit")(params_list, lr=lr, **kwargs)
        elif key == "ademamix8bit":
            opt = _bnb("AdEMAMix8bit")(params_list, lr=lr, **kwargs)
        elif key == "pagedademamix8bit":
            opt = _bnb("PagedAdEMAMix8bit")(params_list, lr=lr, **kwargs)
        elif key == "lion8bit":
            opt = _bnb("Lion8bit")(params_list, lr=lr, **kwargs)
        elif key == "adafactor":
            from transformers.optimization import Adafactor
            for k, v in (("scale_parameter", False), ("relative_step", False), ("warmup_init", False)):
                kwargs.setdefault(k, v)
            opt = Adafactor(params_list, lr=lr, **kwargs)
        elif key == "adamw":
            # Fused AdamW is one CUDA kernel over all 264 factors instead of a Python loop —
            # the "CUDA optimizer" the comparison thread was pointing at. Requires every param
            # on CUDA and floating point, which LoRA factors are.
            kwargs.setdefault("fused", torch.cuda.is_available())
            opt = torch.optim.AdamW(params_list, lr=lr, **kwargs)
        elif key == "prodigy":
            for k, v in (("decouple", True), ("weight_decay", 0.01), ("d_coef", 1.0),
                         ("use_bias_correction", True), ("safeguard_warmup", True)):
                kwargs.setdefault(k, v)
            from fizgig.training.prodigy import Prodigy        # the vendored copy only, never a package
            opt = Prodigy(params_list, lr=lr, **kwargs)
        elif key in ("muon", "muon_me"):
            for k, v in (("adjust_lr_fn", "match_rms_adamw"), ("weight_decay", 0.01),
                         ("momentum", 0.95), ("nesterov", True), ("ns_steps", 5)):
                kwargs.setdefault(k, v)
            flat = ([p for g in params_list for p in g.get("params", ())]
                    if (params_list and isinstance(params_list[0], dict)) else params_list)
            if key == "muon_me":
                from fizgig.training.muon_me import MuonME
                if any(p.dtype != torch.float32 for p in flat):
                    raise ValueError("Muon-ME currently requires FP32 LoRA factors")
                opt = MuonME(params_list, lr=lr, **kwargs)
            elif all(getattr(p, "ndim", 0) == 2 for p in flat):
                # torch.optim.Muon's update with the per-matrix work batched (a LoRA's hundreds of small matrices
                # made its per-parameter loop a third of a MOSS step, #221)
                from fizgig.training.muon import BatchedMuon
                opt = BatchedMuon(params_list, lr=lr, **kwargs)
            else:
                from fizgig.training.muon import Muon
                opt = Muon(params_list, lr=lr, **kwargs)
        elif key in ("polora", "polaris_me"):
            # params is a list of (down, up) pairs from polora_pairs(net); its defaults live in the class
            pairs = [tuple(p) for p in params_list]
            if not pairs or not all(len(p) == 2 and hasattr(p[0], "ndim") for p in pairs):
                raise ValueError("PoLoRA needs (down, up) pairs - build them with polora_pairs(net)")
            from fizgig.training.polora import Polora
            if key == "polaris_me":
                kwargs.setdefault("chunk_memory_mib", 128)
                kwargs.setdefault("magnitude_scale", 3)
                kwargs.setdefault("compile", False)
            opt = Polora(pairs=pairs, lr=lr, **kwargs)
        elif key == "lora_tsd":
            pairs = [tuple(p) for p in params_list]
            if not pairs or not all(len(p) == 2 and hasattr(p[0], "ndim") for p in pairs):
                raise ValueError("LoRA-TSD needs (down, up) pairs - build them with polora_pairs(net)")
            mode = kwargs.pop("research_r13", None)
            if mode is None:
                from fizgig.training.lora_tsd import LoRATSD
                opt = LoRATSD(pairs, lr=lr, **kwargs)
            elif mode == "compact":
                from fizgig.training.vesper import load_compact
                from fizgig.training.r13_preflight import install_r13_preflight
                opt = load_compact()(pairs, lr=lr, **kwargs)
                install_r13_preflight(opt)
            else:
                raise ValueError("Only the compact Vesper-ME candidate is staged in WIP")
        elif key == "soap":
            from fizgig.training.soap import SOAP          # the vendored copy only
            opt = SOAP(params_list, lr=lr, **kwargs)
        elif key == "automagic3":
            from fizgig.training.automagic3 import Automagic3
            # NON-fused: the MiniMax H3 loop clips, masks and snapshots grads between backward
            # and step, and a fused optimizer would update inside backward, ahead of all of it.
            kwargs.setdefault("fused", False)
            opt = Automagic3(params_list, lr=lr, **kwargs)
        elif key == "automagic4":
            from fizgig.training.automagic4 import Automagic4
            kwargs.setdefault("fused", False)     # same reason as v3
            opt = Automagic4(params_list, lr=lr, **kwargs)
        elif "." in name:
            module_path, cls_name = name.rsplit(".", 1)
            opt = getattr(importlib.import_module(module_path), cls_name)(params_list, lr=lr, **kwargs)
        else:
            raise ValueError(f"unknown optimizer {name!r} — use one of {available_optimizers()} "
                             "or a full module.path.ClassName")
    except Exception as e:
        if key in NEW_OPTIMIZERS:        # no AdamW at Prodigy's lr=1.0: say what's wrong and stop
            raise ValueError(f"could not create {name}: {e}") from e
        fallback_lr = 1e-4 if lr >= 0.01 else lr     # an AdamW never runs at another optimizer's high rate
        if fallback_lr != lr:
            logger.warning("[optimizer] could not create %s (%s) — falling back to AdamW at lr=%.1e "
                           "(clamped from %.2g)", name, e, fallback_lr, lr)
        else:
            logger.warning("[optimizer] could not create %s (%s) — falling back to AdamW", name, e)
        return torch.optim.AdamW(params_list, lr=fallback_lr), "adamw (fallback)"

    label = name + (f"({args_str.strip()})" if args_str.strip() else "")
    logger.info("optimizer: %s — %s", label, describe(key))
    return opt, label
