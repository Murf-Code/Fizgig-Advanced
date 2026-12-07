"""Optional local startup timing; standard-library only, no user data in events.

Events contain fixed milestone names, elapsed clocks and PID only. Each process
buffers its own records and flushes a separate JSONL file at a phase boundary.
"""
import atexit
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

_enabled = os.environ.get("FIZGIG_STARTUP_PROFILE") == "1"
_lock = threading.Lock()
_write_lock = threading.Lock()
_flush_pending = False
_events = []
_run = ""
_deadline = time.monotonic() + 180


def enabled():
    return _enabled and time.monotonic() < _deadline


def begin():
    global _run
    if not enabled():
        return False
    with _lock:
        if not _run:
            candidate = os.environ.get("FIZGIG_STARTUP_ID", "")
            _run = candidate if re.fullmatch(r"[0-9a-f]{32}", candidate) else uuid.uuid4().hex
            os.environ["FIZGIG_STARTUP_ID"] = _run
    return True


def mark(phase, *, duration_ms=None):
    if not begin():
        return
    # Milestones are internal constant labels, not requests, URLs or filenames.
    if not isinstance(phase, str) or not re.fullmatch(r"[a-z0-9_.-]{1,80}", phase):
        return
    record = {"phase": phase, "wall_ns": time.time_ns(), "mono_ns": time.monotonic_ns(),
              "pid": os.getpid()}
    if isinstance(duration_ms, (int, float)) and 0 <= duration_ms <= 3600000:
        record["duration_ms"] = round(duration_ms, 3)
    with _lock:
        if len(_events) < 256:
            _events.append(record)


def flush():
    if not _enabled:
        return
    # Serialize file writes, but allow milestone collection during disk I/O.
    with _write_lock:
        with _lock:
            pending = _events[:]
            _events.clear()
        if not pending:
            return
        try:
            root = Path(__file__).resolve().parents[2]
            folder = Path(os.environ.get("FIZGIG_USER_DATA") or root / "user_data") / "logs" / "startup"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"startup-{_run}-{os.getpid()}.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(row, separators=(",", ":")) + "\\n" for row in pending)
        except OSError:
            with _lock:
                _events[:0] = pending
                del _events[256:]


def flush_async():
    global _flush_pending
    if not _enabled:
        return
    with _lock:
        if _flush_pending:
            return
        _flush_pending = True

    def worker():
        global _flush_pending
        try:
            flush()
        finally:
            with _lock:
                _flush_pending = False

    threading.Thread(target=worker, daemon=True).start()


if _enabled:
    atexit.register(flush)
