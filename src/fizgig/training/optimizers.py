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

from fizgig.training.optimizer_metadata import (
    PRODIGY_DEFAULT_ARGS,
    PRODIGY_ONLY_KEYS,
    MUON_DEFAULT_ARGS,
    MUON_ONLY_KEYS,
    POLORA_ONLY_KEYS,
    SOAP_ONLY_KEYS,
    LORA_TSD_ONLY_KEYS,
    _SHARED_MUON_KEYS,
    SHARED_POLORA_KEYS,
    _strip_keys,
    strip_prodigy_args,
    strip_muon_args,
    strip_polora_args,
    PURESOAP_DEFAULT_ARGS,
    PURESOAP_DEFAULT_LR,
    PURESOAP_MAX_PRECOND,
    NEW_OPTIMIZERS,
    PAIR_OPTIMIZERS,
    _CATALOG,
    DEFAULT_OPTIMIZER,
    FT_OPTIMIZERS,
    FT_DEFAULT_OPTIMIZER,
    ft_optimizer,
    available_optimizers,
    describe,
    parse_optimizer_args,
    puresoap_kwargs,
)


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
