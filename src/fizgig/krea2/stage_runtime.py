"""Stage edit and timing contracts, deliberately independent of torch and the web UI."""
import math
import statistics

REQUEST = ".resolution_stage_request.json"


def validate_future(previous, proposed, *, completed, available, crops=False, mid_epoch=False):
    """Permit only edits to not-yet-started stages; preserve the fixed epoch clock.

    completed is the number of fully completed epochs. A mid-epoch checkpoint
    also locks the in-progress stage. Both recipes must already be normalized.
    """
    from fizgig.krea2.resolution_staging import _canonical_recipe, at_epoch
    old = _canonical_recipe({"stages": previous})["stages"]
    new = _canonical_recipe({"stages": proposed})["stages"]
    if not old or not new or not isinstance(completed, int) or completed < 0:
        raise ValueError("Invalid stage schedule.")
    old_total = sum(s["epochs"] for s in old)
    if completed > old_total or (mid_epoch and completed == old_total):
        raise ValueError("Invalid completed epoch count.")
    if sum(s["epochs"] for s in new) != old_total:
        raise ValueError("Live editing currently keeps the total epoch count fixed.")
    # Stage 1 defines the primary cache and the initial optimizer recipe.
    locked = max(1, at_epoch(old, completed - 1)[0] + 1 if completed else 0)
    if mid_epoch:
        locked = max(locked, at_epoch(old, completed)[0] + 1)
    if new[:locked] != old[:locked]:
        raise ValueError("A started stage cannot be changed.")
    if available is None:
        return new  # the web runner will prepare the missing views before the stage starts
    first_mp = old[0]["mp"]
    for stage in new[locked:]:
        mp = stage["mp"]
        if mp != first_mp and f"whole-{mp:g}" not in available:
            raise ValueError(f"{mp:g} MP is not cached for this run.")
        if crops and f"crop-{mp:g}" not in available:
            raise ValueError(f"{mp:g} MP detail crops are not cached for this run.")
    return new


EMA_LABELS = {"Off": "Off", "0.98": "0.98 (recommended)",
              "0.99": "0.99 (stronger)", "0.995": "0.995 (long runs only)"}


def ema_recipe(value, cpu=False):
    """Canonical Krea 2 stage EMA mode; off never has a CPU shadow."""
    token = str(value if value is not None else "0.98").strip().split(" ")[0]
    if token.lower() in ("off", "0", "0.0"):
        token = "Off"
    if token not in EMA_LABELS:
        raise ValueError("Choose Off, 0.98, 0.99 or 0.995 for a stage's EMA.")
    cpu = cpu is True or str(cpu).lower() in ("1", "true", "on", "yes")
    return [token, bool(cpu and token != "Off")]


def ema_at(stages, index, initial):
    recipe = initial
    for stage in stages[:index+1]:
        recipe = stage.get("ema", recipe)
    return list(recipe)


FROZEN_PAYLOAD = "stage_frozen.safetensors"
FROZEN_ADAPTER = "resolution_stage_frozen"


def batch_recipe(value):
    n = float(value)
    if not math.isfinite(n) or not n.is_integer() or int(n) not in (1, 2, 3, 4, 6, 8):
        raise ValueError("Choose a fixed batch size (1, 2, 3, 4, 6 or 8).")
    return int(n)


def batch_at(stages, index, initial):
    batch = initial
    for stage in stages[:index+1]:
        batch = stage.get("batch", batch)
    return batch_recipe(batch)


def rank_recipe(rank, alpha):
    r, a = float(rank), float(alpha)
    if not math.isfinite(r) or not r.is_integer() or r <= 0 or not math.isfinite(a) or a <= 0:
        raise ValueError("Choose a positive whole rank and positive alpha.")
    return [int(r), a]


def rank_at(stages, index, initial):
    recipe = initial
    for stage in stages[:index+1]:
        recipe = stage.get("rank", recipe)
    return list(recipe)


def frozen_rank_at(stages, index, initial):
    if initial is None:
        return 0
    frozen, recipe = 0, list(initial)
    for stage in stages[:index+1]:
        nxt = stage.get("rank", recipe)
        if nxt != recipe:
            frozen += recipe[0]
            recipe = nxt
    return frozen



def ema_eval_parameters(raw, ema_state, identity):
    """Reconstruct a checkpoint's EMA in named native parameter coordinates."""
    import torch
    from fizgig.training.numerical_safety import require_finite_tensors
    entries = (identity or {}).get("adapter") or []
    shadows = ema_state.get("shadow") or []
    if (len(entries) != len(shadows) or len(entries) != len(raw)
            or {entry[0] for entry in entries} != set(raw)):
        raise ValueError("Stage EMA parameter identity differs from native adapter")
    output = {}
    for (name, shape), shadow in zip(entries, shadows):
        if (not torch.is_tensor(shadow) or list(shadow.shape) != shape
                or shadow.shape != raw[name].shape or not shadow.is_floating_point()):
            raise ValueError(f"Stage EMA tensor layout differs: {name}")
        output[name] = shadow.detach().to("cpu", torch.float32).contiguous()
    require_finite_tensors(output.items(), "stage EMA factors")
    return output


def freeze_ema_factors(raw, ema_state, identity, targets):
    """Freeze the actual adapter used by the preceding stage's samples.

    The saved native parameter identity gives the exact EMA shadow order.
    targets maps native module paths to (down, up, alpha) file keys.
    Keep the previous alpha and rank; never reinterpret old factors using
    the new residual's recipe. Reject ambiguous or malformed checkpoints.
    """
    import torch
    from fizgig.training.numerical_safety import require_finite_tensors

    expected = {}
    for module, (ka, kb, ks) in targets.items():
        expected[module + ".0.weight"] = ka
        expected[module + ".1.weight"] = kb
        if ks not in raw:
            raise ValueError(f"Missing frozen stage alpha: {ks}")
    result = dict(raw)
    average = ema_eval_parameters({name: raw[key] for name, key in expected.items()},
                                  ema_state, identity)
    result.update({expected[name]: value for name, value in average.items()})
    return result



def schedule_free_eval_parameters(raw, optimizer_state, identity):
    """Reconstruct Prodigy+SF's inference weights from a sealed raw state.

    The optimizer's native eval transform is y.lerp(z, 1 - 1/beta1).
    Parameter identity, not dictionary iteration or shape alone, owns z.
    This works for same-rank fresh optimizer switches and rank freezes.
    """
    import torch
    from fizgig.training.numerical_safety import require_finite_tensors

    groups = optimizer_state["param_groups"]
    owners = (identity or {}).get("groups") or []
    if len(groups) != len(owners):
        raise ValueError("Schedule-free handoff optimizer group identity differs")
    output = dict(raw)
    seen = set()
    for group, entries in zip(groups, owners):
        if len(group["params"]) != len(entries):
            raise ValueError("Schedule-free handoff parameter count differs")
        use_sf = group.get("use_schedulefree")
        if use_sf and not group.get("train_mode"):
            raise ValueError("Schedule-free checkpoint is not in raw train mode")
        beta1 = float(group["betas"][0]) if use_sf else 1.
        if not 0 < beta1 <= 1:
            raise ValueError("Invalid schedule-free beta1")
        for pid, (name, shape) in zip(group["params"], entries):
            if name in seen or name not in raw or list(raw[name].shape) != shape:
                raise ValueError("Schedule-free handoff parameter identity differs")
            seen.add(name)
            if not use_sf:
                continue
            z = optimizer_state["state"].get(pid, {}).get("z")
            if z is not None:
                if not torch.is_tensor(z) or z.shape != raw[name].shape or z.dtype != raw[name].dtype:
                    raise ValueError(f"Invalid schedule-free z layout: {name}")
                output[name] = raw[name].detach().cpu().lerp(z.detach().cpu(), 1. - 1. / beta1)
    if seen != set(raw):
        raise ValueError("Schedule-free handoff did not cover every trainable parameter")
    require_finite_tensors(output.items(), "schedule-free handoff weights")
    return output


def freeze_schedule_free_factors(raw, optimizer_state, identity, targets):
    """Map sampled schedule-free parameter coordinates back to native file keys."""
    keys = {name + suffix: key for name, (ka, kb, _) in targets.items()
            for suffix, key in ((".0.weight", ka), (".1.weight", kb))}
    averaged = schedule_free_eval_parameters({name: raw[key] for name, key in keys.items()},
                                             optimizer_state, identity)
    return {**raw, **{keys[name]: value for name, value in averaged.items()}}


def concat_native_factors(states, triples):
    """Exact real-arithmetic concatenation of native LoRA deltas, on CPU.

    No dense matrix, SVD, truncation or optimizer moment migration. The
    resulting rank is the sum of component ranks, alpha equals that rank.
    """
    import torch
    from fizgig.training.numerical_safety import require_finite_tensors
    triples = list(triples)
    keys = {key for triple in triples for key in triple}
    if not states or any(set(state) != keys for state in states):
        raise ValueError("Stage adapters must cover the exact same native target keys.")
    output = {}
    for ka, kb, ks in triples:
        down, up = [], []
        for state in states:
            a, b, alpha = state[ka], state[kb], state[ks]
            if (a.ndim != 2 or b.ndim != 2 or a.shape[0] <= 0 or
                    a.shape[0] != b.shape[1] or alpha.numel() != 1):
                raise ValueError(f"Invalid native stage factors: {ka}")
            if down and (a.shape[1] != down[0].shape[1] or b.shape[0] != up[0].shape[0]):
                raise ValueError(f"Stage target dimensions differ: {ka}")
            require_finite_tensors(((ka, a), (kb, b), (ks, alpha)), "stage factors")
            scale = float(alpha.item()) / a.shape[0]
            down.append(a.detach().to("cpu", torch.float32))
            up.append(b.detach().to("cpu", torch.float32) * scale)
        output[ka] = torch.cat(down, dim=0).contiguous()
        output[kb] = torch.cat(up, dim=1).contiguous()
        output[ks] = torch.tensor(float(output[ka].shape[0]), dtype=torch.float32)
    require_finite_tensors(output.items(), "combined stage factors")
    return output


def required_views(stages, stage, *, crops=False):
    """The primary whole-image cache is always resident in the dataset plan."""
    mp = stage["mp"]
    return ({f"whole-{mp:g}"} if mp != stages[0]["mp"] else set()) | (
        {f"crop-{mp:g}"} if crops else set())


def estimate_remaining(stages, observations, *, completed=0):
    """Training-only seconds using exact stage recipes observed in this run.

    No extrapolation across unknown MP, optimizer, reinforcement, or other
    recipe changes. Return unknown stages explicitly; sampling/cache/save
    overhead is not part of the estimate.
    """
    def key(row):
        return (float(row["mp"]), row["optimizer"], float(row["lr"]),
                str(row.get("args", "")), float(row.get("reinforce", 0)),
                int(row.get("swap", -1)), tuple(row.get("ema") or ()), tuple(row.get("rank") or ()), int(row.get("batch") or 1), int(row.get("frozen_rank") or 0))
    samples = {}
    for row in observations:
        sec = float(row["seconds"])
        if math.isfinite(sec) and sec > 0:
            samples.setdefault(key(row), []).append(sec)
    out = []
    for row in stages:
        epochs = max(0, int(row["epochs"]) - completed)
        completed = max(0, completed - int(row["epochs"]))
        rate = samples.get(key(row), [])
        out.append({"epochs": epochs, "samples": len(rate),
                    "seconds": 0 if not epochs else statistics.median(rate) * epochs if rate else None})
    return {"stages": out,
            "seconds": sum(r["seconds"] for r in out) if all(r["seconds"] is not None for r in out) else None}
