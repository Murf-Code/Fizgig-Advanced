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
                int(row.get("swap", -1)), tuple(row.get("ema") or ()))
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
