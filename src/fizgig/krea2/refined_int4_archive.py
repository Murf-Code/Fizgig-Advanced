"""Identity of the selected Krea 2 Refined INT4 projection archive.

This is an opt-in integration primitive, not a model loader or download URL.
The locked file is the exact Phase 9 archive subsequently used for training.
"""
import hashlib
from pathlib import Path

ARCHIVE_SHA256 = "80364891a77bb0f0b8b2bf563eeedbf333644bbe0036df6349a3dee4054df251"
ARCHIVE_BYTES = 6_457_440_864
PAYLOAD_BYTES = 6_457_393_152
PROJECTION_COUNT = 224
ARCHIVE_PROTOCOL = "q4-nibble-execution-v2"
REPLAY_CACHE_MIB = 256


def verify_refined_archive(path: str | Path) -> Path:
    """Reject missing, wrong-sized or modified archives before model loading.

    The eventual loader must additionally bind the raw BF16 source and check
    projection inventory, layout and codec. Never silently fall back to INT8.
    """
    archive = Path(path).expanduser().resolve(strict=True)
    if not archive.is_file():
        raise ValueError("Refined INT4 archive must be a regular file")
    with archive.open("rb") as stream:
        import os
        before = os.fstat(stream.fileno())
        if before.st_size != ARCHIVE_BYTES:
            raise ValueError("Refined INT4 archive size mismatch")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    current = archive.stat()
    def identity(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError("Refined INT4 archive changed during verification")
    if digest != ARCHIVE_SHA256:
        raise ValueError("Refined INT4 archive SHA256 mismatch")
    return archive

def qualification_recipe(*, family, precision, archive_path, global_replay,
                         selective, optimizer, swap, auto_batch, auto_reclaim):
    """Initial fixed-config runtime gate, not the eventual Auto policy."""
    if precision != "refined_int4":
        if archive_path:
            raise ValueError("Refined INT4 archive supplied without Refined INT4 precision")
        return None
    if (family != "krea2" or not global_replay or selective
            or optimizer.strip().lower() != "muon_me" or swap != 26
            or auto_batch or auto_reclaim):
        raise ValueError("Refined INT4 qualification requires Krea 2 unrestricted Global Replay, "
                         "Muon-ME, 26 fixed swaps, fixed batch size and automatic VRAM reclaim off")
    if not archive_path:
        raise ValueError("Refined INT4 qualification requires the locked local archive")
    return {"precision": "refined_int4", "archive_sha256": ARCHIVE_SHA256,
            "protocol": ARCHIVE_PROTOCOL}


def require_resume_base(saved, requested):
    """No silent change to or from the packed training base on resume."""
    if saved != requested:
        raise RuntimeError("Refined INT4 checkpoint base identity differs; start fresh from exported LoRA weights")

PIN_KEY = "__refined_int4_launch"
MODEL_KEYS = ("krea2_raw_dit", "krea2_refined_int4")


def pin_launch(values, models):
    """Freeze the explicit selected base for web queue/history.

    File bytes are still checked by the loader at launch. This is a
    reference to the exact supported archive identity, not a new hash
    calculated from an untrusted preference file.
    """
    values = dict(values)
    if values.get("FAMILY_PRECISION") != "Refined INT4":
        values.pop(PIN_KEY, None)
        return values
    paths = {}
    for key in MODEL_KEYS:
        path = str(models.get(key) or "").strip()
        if not path:
            raise ValueError("Refined INT4 launch requires RAW and packed archive paths")
        paths[key] = str(Path(path).expanduser().resolve())
    values[PIN_KEY] = {"precision": "refined_int4", "swap": 26,
                       "archive_sha256": ARCHIVE_SHA256, "protocol": ARCHIVE_PROTOCOL,
                       "models": paths}
    return values


def pinned_models(family, values):
    """Restore a queued/history selection without rereading Preferences."""
    pin = values.get(PIN_KEY)
    if pin is None:
        return {}
    if (family != "krea2" or not isinstance(pin, dict)
            or values.get("FAMILY_PRECISION") != "Refined INT4"
            or pin.get("precision") != "refined_int4" or pin.get("swap") != 26
            or pin.get("archive_sha256") != ARCHIVE_SHA256
            or pin.get("protocol") != ARCHIVE_PROTOCOL):
        raise ValueError("Queued Refined INT4 selection differs from the pinned base")
    paths = pin.get("models")
    if (not isinstance(paths, dict) or set(paths) != set(MODEL_KEYS)
            or any(not isinstance(p, str) or not p or not Path(p).is_absolute() for p in paths.values())):
        raise ValueError("Queued Refined INT4 model paths are invalid")
    return dict(paths)

def preserve_edit_pin(family, values, previous, *, history_values=None):
    """Server-owned queue identity: never accept a replacement pin from a form."""
    out = dict(values)
    out.pop(PIN_KEY, None)
    pin = previous.get(PIN_KEY)
    if history_values is not None:
        saved = history_values.get(PIN_KEY)
        if pin is not None and saved != pin:
            raise ValueError("Queued Continue base differs from saved run")
        pin = saved
    if pin is not None:
        if family != "krea2" or out.get("FAMILY_PRECISION") != "Refined INT4":
            raise ValueError("Keep the queued Refined INT4 base; add a new job to change precision")
        out[PIN_KEY] = pin
        pinned_models(family, out)
    return out

def qualify_workload(rank, alpha, megapixels, *, actual_bucket_mp=None):
    """Restrict the initial qualification to the tested 32/32 ~1 MP envelope.

    1024 squared is 1.048576 decimal MP. This is a temporary release
    qualification bound, not a claim about maximum supported resolution.
    """
    import math
    try:
        rank, alpha, mp = float(rank), float(alpha), float(megapixels)
        actual = mp if actual_bucket_mp is None else float(actual_bucket_mp)
    except (TypeError, ValueError):
        raise ValueError("Refined INT4 qualification requires a verified rank and resolution") from None
    if (rank != 32 or alpha != 32 or not math.isfinite(mp) or not math.isfinite(actual)
            or not 0 < mp <= 1.048576 or not 0 < actual <= 1.048576):
        raise ValueError("Refined INT4 qualification requires rank/alpha 32/32 and at most 1024² pixels per bucket")


def release_restored_anchors(meta):
    """Drop serialized anchor references once the driver owns validated clones."""
    selector = meta.get("selective_global_replay")
    if isinstance(selector, dict):
        selector.pop("anchors", None)
    rng = meta.get("_global_rng_state")
    if isinstance(rng, dict):
        rng.pop("selective_anchors", None)

def resolve_saved_base(requested_precision, requested_swap, saved):
    """Restore a sealed Krea2 checkpoint's resolved execution base."""
    if not isinstance(saved, dict):
        raise ValueError("Invalid saved Krea2 base")
    p, n = saved.get("precision"), saved.get("swap")
    if (p not in ("bf16", "int8", "nf4", "refined_int4")
            or type(n) is not int or not 0 <= n <= 26):
        raise ValueError("Invalid saved Krea2 precision or swap")
    if requested_precision not in ("auto", p) or requested_swap not in (-1, n):
        raise ValueError("Resume requires the saved Krea2 precision and swap; start fresh to change the base")
    return p, n

