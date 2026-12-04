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

