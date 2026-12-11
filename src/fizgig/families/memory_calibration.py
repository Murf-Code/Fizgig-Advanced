"""Local fine-tune, clip and Anima/SDXL LoRA observations. No upload or automatic fit claims.

The actual allocator high-water is kept separately from the predicted reference
and preview phase. Exact recipe matching is intentionally conservative; no
lowering of a launch budget or change of rotation layout is inferred from it.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

KEEP = 128
VERSION = 2


def directory():
    from fizgig.user_data import USER_DATA
    return Path(USER_DATA) / "memory_calibration"


def revision(path):
    try:
        st = os.stat(path)
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    except (OSError, TypeError):
        return None


def hardware():
    import torch
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {"gpu": p.name, "bytes": p.total_memory, "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda), "hip": str(getattr(torch.version, "hip", None)),
            "sim": os.environ.get("FIZGIG_SIM_VRAM_GB", "")}


def still_lora(family, run):
    """Local evidence for ordinary Anima/SDXL still-image LoRA workloads."""
    return (family in ("anima", "sdxl") and bool(run.get("portable_reference_ordinary"))
            and not run.get("finetune") and not run.get("video_reference")
            and str(run.get("network_type") or "").lower() == "lora"
            and not any(run.get(k) for k in ("train_blocks", "training_adapter", "context_lora_path",
                                             "global_replay", "selective_global_replay")))


def profile(family, run, result, mp, batch, hw):
    model = revision(run.get("dit_path"))
    if model is None or not hw:
        return None
    fine = bool(run.get("finetune"))
    video = run.get("video_reference")
    still = still_lora(family, run)
    if not fine and not video and not still:
        return None
    if video and video.get("invalid"):
        return None
    if fine and not result.get("ft_windows"):
        return None
    if not fine and (result.get("precision") is None or result.get("swap") is None):
        return None
    recipe = {"v": VERSION, "family": family, "model": model, "hardware": hw,
            "mode": "finetune" if fine else run.get("network_type", "lora"),
            "train_blocks": sorted(run.get("train_blocks") or []),
            "replay": bool(run.get("global_replay")), "selective": bool(run.get("selective_global_replay")),
            "precision": "nf4" if fine else result["precision"],
            "swap": 0 if fine else result["swap"],
            "windows": result.get("ft_windows") if fine else None,
            "stream": bool(result.get("ft_streamed")) if fine else None,
            "optimizer": result.get("ft_optimizer") if fine else run.get("optimizer_type"),
            "args": "" if fine else (run.get("optimizer_args") or ""),
            "rank": None if fine else run.get("network_dim"),
            "lokr_factor": None if fine else run.get("lokr_factor"),
            "ema": None if fine else run.get("ema_decay"),
            "frozen": [revision(run.get(k)) for k in ("training_adapter", "context_lora_path")],
            "options": {str(k): str(v) for k, v in (run.get("family_options") or {}).items()},
            "held_grads": bool(run.get("ft_held_grads")) if fine else None,
            "fused": bool(run.get("ft_fused")) if fine else None,
            "accum": run.get("gradient_accumulation_steps", 1),
            "checkpointing": run.get("gradient_checkpointing", "auto"),
            "compile": str(run.get("compile_blocks", "auto")).lower(),
            "mp": round(float(mp), 4), "batch": int(batch),
            "clip": [int(video["latent_frames"]), round(float(video["spatial_mp"]), 4)] if video else None}
    if still:
        # Form values are strings, whereas the training CLI uses numbers.
        # Normalize only fields whose numerical meaning is known; do not
        # merge distinct optimizer recipes or resolved runtime layouts.
        try:
            alpha = float(run.get("network_alpha"))
            ema = float(run.get("ema_decay") or 0.)
            if not math.isfinite(alpha) or not math.isfinite(ema):
                return None
        except (ValueError, TypeError, OverflowError):
            return None
        recipe.update(still_lora=True, alpha=alpha, ema=ema,
                      auto_reclaim=bool(run.get("auto_reclaim")),
                      previews=bool(run.get("previews")),
                      preview_mp=round(float(run.get("preview_mp") or 0.), 6))
    return recipe


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def record(recipe, run_id, *, predicted, measured, preview=None, complete=False, runtime=None, phases=None, path=None):
    """One atomic file per run, bounded locally; never mixes partial rotations into matches."""
    if recipe is None or not _finite(measured) or measured <= 0:
        return
    root = Path(path) if path is not None else directory()
    root.mkdir(parents=True, exist_ok=True)
    # Include the recipe so a changed layout during a run cannot overwrite another.
    runtime = runtime or {}
    resolved = {k: v for k, v in runtime.items() if k not in ("epoch", "windows_seen")}
    key = hashlib.sha256(_json([recipe, resolved, str(run_id)]).encode()).hexdigest()
    target = root / (key + ".json")
    row = {"profile": recipe, "t": time.time(), "predicted_gib": predicted if _finite(predicted) else None,
           "training_reserved_gib": measured, "preview_reserved_gib": preview if _finite(preview) else None,
           "complete": bool(complete), "runtime": runtime, "resolved": resolved,
           "phase_peaks_gib": {k:v for k,v in (phases or {}).items() if _finite(v)}}
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as f:
            name = f.name
            f.write(_json(row))
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, target)
        name = None
        entries = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for p in entries[KEEP:]:
            p.unlink(missing_ok=True)
    finally:
        if name:
            try:
                os.unlink(name)
            except OSError:
                pass


def matching(recipe, *, path=None):
    if recipe is None:
        return []
    root = Path(path) if path is not None else directory()
    rows = []
    for p in root.glob("*.json"):
        try:
            row = json.loads(p.read_text(encoding="utf-8"))
            if (isinstance(row, dict) and row.get("complete") and _json(row.get("profile")) == _json(recipe)
                    and _finite(row.get("training_reserved_gib"))
                    and isinstance(row.get("resolved", {}), dict)):
                _json(row.get("resolved", {}))  # reject malformed runtime JSON in this record only
                rows.append(row)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return rows


def annotate(result, recipe, *, path=None):
    rows = matching(recipe, path=path)
    if not rows:
        return result
    groups = {}
    for row in rows:
        groups.setdefault(_json(row.get("resolved", {})), []).append(row)
    variants = []
    for key, group in sorted(groups.items()):
        peak = max(r["training_reserved_gib"] for r in group)
        phases = {}
        for row in group:
            phase_values = row.get("phase_peaks_gib")
            for phase, value in (phase_values if isinstance(phase_values, dict) else {}).items():
                if _finite(value):
                    phases[phase] = max(phases.get(phase, 0.), value)
        variants.append({"runtime": json.loads(key), "runs": len(group),
                         "training_reserved_gib": peak, "phase_peaks_gib": phases})
    result["local_calibration"] = {"runs": len(rows), "variants": variants}
    if len(variants) != 1:
        note = f" Local calibration: {len(rows)} observations in {len(variants)} distinct runtime configurations; no combined peak."
    else:
        peak = variants[0]["training_reserved_gib"]
        ref = result.get("peak_gb")
        delta = peak-ref if _finite(ref) else None
        result["local_calibration"].update(training_reserved_gib=peak, reference_delta_gib=delta)
        note = f" Local calibration: {len(rows)} matching requested recipe run(s), observed training reserved peak {peak:.2f} GiB."
        if delta is not None:
            note += f" {delta:+.2f} GiB versus this reference."
    result["reference_reason"] = (result.get("reference_reason") or "") + note + " Advisory only; resolved runtime may differ."
    return result
