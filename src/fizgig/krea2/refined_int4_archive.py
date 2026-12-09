"""Identity of the selected Krea 2 Refined INT4 projection archive.

This is an opt-in integration primitive, not a model loader or download URL.
The locked file is the exact Phase 9 archive subsequently used for training.
"""
import hashlib
import os
from pathlib import Path

ARCHIVE_SHA256 = "80364891a77bb0f0b8b2bf563eeedbf333644bbe0036df6349a3dee4054df251"
ARCHIVE_BYTES = 6_457_440_864
ARCHIVE_REPO = "Murf-Codes/Krea-2-RAW-Refined-INT4"
ARCHIVE_FILENAME = "krea2-raw-refined-int4.safetensors"
ARCHIVE_LOCAL_NAMES = (ARCHIVE_FILENAME, "q4-refined-research.safetensors")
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
    import os
    def identity(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    # Windows/filesystems can return different metadata via stat(path) and
    # fstat(fd) for the same file. Compare each API only against itself.
    # Reopen the current pathname while the hashed handle is still live to
    # check that the descriptor identity agrees, not a different stat API.
    path_before = archive.stat()
    with archive.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != ARCHIVE_BYTES or path_before.st_size != ARCHIVE_BYTES:
            raise ValueError("Refined INT4 archive size mismatch")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
        if identity(before) != identity(after):
            raise ValueError("Refined INT4 archive changed during verification (open file)")
        with archive.open("rb") as current:
            reopened = os.fstat(current.fileno())
        if identity(after) != identity(reopened):
            raise ValueError("Refined INT4 archive changed during verification (reopened file)")
        if identity(path_before) != identity(archive.stat()):
            raise ValueError("Refined INT4 archive changed during verification (path)")
    if digest != ARCHIVE_SHA256:
        raise ValueError("Refined INT4 archive SHA256 mismatch")
    return archive

def packed_optimizer_supported(optimizer):
    """Known LoRA memory models, independent of frozen base precision."""
    from fizgig.families.vram_plan import STATE_BYTES
    key = str(optimizer or "").strip().lower()
    return key in STATE_BYTES and key != "cmuon"


def qualification_recipe(*, family, precision, archive_path, global_replay,
                         selective, optimizer, swap, auto_batch, auto_reclaim,
                         allow_auto_swap=False, estimate_without_archive=False):
    """Guard the supported workload; only estimates may omit archive presence."""
    if precision != "refined_int4":
        if archive_path:
            raise ValueError("Refined INT4 archive supplied without Refined INT4 precision")
        return None
    problems = []
    if family != "krea2":
        problems.append("requires Krea 2")
    if selective and not global_replay:
        problems.append("Selective block check requires Global Replay")
    if not packed_optimizer_supported(optimizer):
        problems.append("optimizer has no supported LoRA memory model")
    if type(swap) is not int or not (0 <= swap <= 26 or (allow_auto_swap and swap == -1)):
        problems.append("block swap must be within 0–26" + (" or Auto" if allow_auto_swap else ""))
    if auto_batch:
        problems.append("set an explicitly selected fixed batch size")
    # Reclaim relocates frozen packed storage between optimizer steps.
    if problems:
        raise ValueError("Refined INT4: " + "; ".join(problems))
    if not archive_path and not estimate_without_archive:
        raise ValueError("Refined INT4 qualification requires the locked local archive")
    return {"precision": "refined_int4", "archive_sha256": ARCHIVE_SHA256,
            "protocol": ARCHIVE_PROTOCOL}


def require_resume_base(saved, requested):
    """No silent change to or from the packed training base on resume."""
    if saved != requested:
        raise RuntimeError("Refined INT4 checkpoint base identity differs; start fresh from exported LoRA weights")

PIN_KEY = "__refined_int4_launch"
MODEL_KEYS = ("krea2_raw_dit", "krea2_refined_int4")


LEGACY_NF4_NOTICE = ("Legacy Krea 2 NF4 changed to Auto for this new run. Auto can select Native INT8 "
                     "or Refined INT4; saved runs keep their original base.")


def migrate_fresh_precision(desc, values):
    """Editable drafts only. Never pass queued jobs or checkpoints through this migration."""
    if getattr(desc, "key", "") != "krea2":
        return False
    from fizgig.families import launch
    label = str(values.get("FAMILY_PRECISION") or "").strip()
    if label.lower() != "nf4" and launch.precision_key(desc, label) != "nf4":
        return False
    values["FAMILY_PRECISION"] = dict(desc.precision_labels or ()).get("auto", launch.PRECISION_LABELS["auto"])
    return True


def moved_execution_base(reported_precision, checkpoint):
    """A helper must bind its launch to the checkpoint, not the source's UI pin."""
    saved = checkpoint.get("resolved_krea2_base")
    packed = checkpoint.get("refined_int4_base")
    choices = ("bf16", "int8", "nf4", "refined_int4")
    if saved is None:
        if reported_precision not in choices:
            raise ValueError("The original Krea 2 precision could not be verified; resume on the source computer.")
        precision, swap = reported_precision, -1
    else:
        precision, swap = resolve_saved_base("auto", -1, saved)
        if reported_precision in choices and reported_precision != precision:
            raise ValueError("The reported Krea 2 precision differs from the checkpoint.")
    expected = ({"precision": "refined_int4", "archive_sha256": ARCHIVE_SHA256,
                 "protocol": ARCHIVE_PROTOCOL} if precision == "refined_int4" else None)
    try:
        require_resume_base(packed, expected)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    return precision, swap


def requested_swap(text):
    """Mirror the form's swap parser without importing GUI/dataset dependencies."""
    import re
    raw = str(text or "").strip()
    if raw.lower().startswith("auto"):
        return -1
    m = re.match(r"\d+", raw)
    return int(m.group()) if m else 0


def pin_launch(values, models, *, allow_download=False):
    """Freeze the explicit selected base for web queue/history.

    File bytes are still checked by the loader at launch. This is a
    reference to the exact supported archive identity, not a new hash
    calculated from an untrusted preference file.
    """
    values = dict(values)
    label = str(values.get("FAMILY_PRECISION") or "").strip()
    manual = label.lower() in ("refined int4", "refined_int4")
    automatic = not label or label.lower().startswith("auto")
    if not manual and not automatic:
        values.pop(PIN_KEY, None)
        return values
    # Existing pins keep their original policy; newly created web jobs can
    # pin the locked archive identity even before its bytes are downloaded.
    existing = values.get(PIN_KEY)
    allow_download = (existing.get("allow_download") is True if existing is not None
                      else bool(allow_download))
    # Auto pins the available candidate sources before deferred selection.
    # A job queued while another run is busy resolves against live budgets
    # at its own trainer startup, not the other run's free memory.
    paths = {}
    for key in MODEL_KEYS:
        path = str(models.get(key) or "").strip()
        if automatic and key == MODEL_KEYS[1]:
            if PIN_KEY not in values and not available_archive(path):
                path = ""  # pin absence, too: later Preferences must not add a candidate
            paths[key] = str(Path(path).expanduser().resolve()) if path else ""
            continue
        if key == MODEL_KEYS[1] and allow_download and not available_archive(path):
            paths[key] = ""
            continue
        if not path:
            if automatic:
                return values  # existing missing-model validation will refuse the launch
            raise ValueError("Refined INT4 launch requires RAW and packed archive paths")
        paths[key] = str(Path(path).expanduser().resolve())
    swap = requested_swap(values.get("BLOCKS_SWAP"))
    values[PIN_KEY] = {"precision": "refined_int4" if manual else "auto", "swap": swap,
                       "archive_sha256": ARCHIVE_SHA256, "protocol": ARCHIVE_PROTOCOL,
                       "models": paths}
    if allow_download:
        values[PIN_KEY]["allow_download"] = True
    return values


def pinned_models(family, values):
    """Restore a queued/history selection without rereading Preferences."""
    pin = values.get(PIN_KEY)
    if pin is None:
        return {}
    label = str(values.get("FAMILY_PRECISION") or "").strip().lower()
    p = ("refined_int4" if label in ("refined int4", "refined_int4") else
         "auto" if not label or label.lower().startswith("auto") else None)
    if (family != "krea2" or not isinstance(pin, dict)
            or p is None or pin.get("precision") != p
            or type(pin.get("swap")) is not int or not -1 <= pin["swap"] <= 26
            or pin["swap"] != requested_swap(values.get("BLOCKS_SWAP"))
            or pin.get("archive_sha256") != ARCHIVE_SHA256
            or pin.get("protocol") != ARCHIVE_PROTOCOL):
        raise ValueError("Queued Refined INT4 selection differs from the pinned base")
    paths = pin.get("models")
    if (not isinstance(paths, dict) or set(paths) != set(MODEL_KEYS)
            or any(not isinstance(v, str) or
                   (not Path(v).is_absolute() and not ((p == "auto" or pin.get("allow_download") is True)
                    and k == MODEL_KEYS[1] and v == ""))
                   for k, v in paths.items())):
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
        if family != "krea2":
            raise ValueError("Keep the queued Krea 2 base; add a new job to change precision")
        out[PIN_KEY] = pin
        pinned_models(family, out)
    return out

def qualify_workload(rank, alpha, megapixels, *, actual_bucket_mp=None):
    """Validate LoRA settings; the joint planner, not a fixed rank/MP cap,
    determines whether this workload fits. Alpha zero has the ordinary
    LoRA default semantics; it does not change the allocation size.
    """
    import math
    try:
        rank, alpha, mp = float(rank), float(alpha), float(megapixels)
        actual = mp if actual_bucket_mp is None else float(actual_bucket_mp)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Refined INT4 requires a valid rank, alpha and resolution") from None
    if (not all(math.isfinite(v) for v in (rank, alpha, mp, actual))
            or rank < 1 or not rank.is_integer() or alpha < 0
            or mp <= 0 or actual <= 0):
        raise ValueError("Refined INT4 requires a positive integer rank, nonnegative alpha and positive resolution")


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



def available_archive(path):
    """Cheap eligibility check; the loader still verifies exact SHA256."""
    import os
    try:
        return bool(path and os.path.isfile(path) and os.path.getsize(path) == ARCHIVE_BYTES)
    except OSError:
        return False


def ensure_local_archive(path):
    if os.environ.get("FIZGIG_VRAM_CALIBRATION") == "1" and not available_archive(path):
        raise RuntimeError("Calibration requires an installed Refined INT4 archive; downloads are disabled.")
    """Training-only first-use download of the exact locked release.

    The existing fetcher verifies SHA256 before linking Preferences; the
    training loader independently re-verifies the archive before loading.
    """
    if available_archive(path):
        return str(Path(path).expanduser().resolve())
    from fizgig import user_data
    from fizgig.scripts.fetch_models import fetch_refined_int4, _load_prefs
    import os
    print("[Refined INT4] Downloading or locating the verified archive before training.", flush=True)
    if not fetch_refined_int4(user_data.MODELS_DIR, user_data.PREFS_FILE):
        raise RuntimeError("Refined INT4 archive download failed; retry or set the verified archive in Preferences.")
    linked = str(_load_prefs(user_data.PREFS_FILE).get("krea2_refined_int4") or "").strip()
    resolved = os.path.abspath(os.path.join(user_data.BASE_DIR, linked)) if linked else ""
    if not available_archive(resolved):
        raise RuntimeError("Refined INT4 archive was not linked; check Preferences and retry.")
    return resolved


def auto_recipe(*, global_replay, selective, optimizer, rank, alpha,
                auto_batch, auto_reclaim, ordinary=True):
    """Shared cheap Auto eligibility; no CUDA or file access."""
    if (not ordinary or (selective and not global_replay) or auto_batch
            or not packed_optimizer_supported(optimizer)):
        return False
    try:
        qualify_workload(rank, alpha, 1.0)
    except ValueError:
        return False
    return True


def auto_device_supported():
    try:
        import torch
        from .refined_int4_loader import check_device
        check_device(torch.device("cuda"))
        return True
    except (ImportError, RuntimeError, OSError, ValueError, AssertionError):
        return False
