"""Optional mid-epoch best LoRA checkpoint selection.

Pure score bookkeeping. The trainer alone owns LoRA writes, after a completed optimizer
step or a fixed-validation pass. An unsuccessful file write MUST NOT advance the best score.

Training scores use a complete rolling window, not one unusually easy image/noise
sample. Validation scores come from repeated fixed images/timesteps. Both have a
relative improvement requirement and a minimum gap between checkpoint writes.
"""
from collections import deque
import json
import math
import os


MODES = ("off", "train", "validation")
DEFAULT_WINDOW = 128
DEFAULT_COOLDOWN = 100
DEFAULT_MIN_DELTA = 0.005  # 0.5% relative improvement


class RollingBest:
    def __init__(self, mode, *, window=DEFAULT_WINDOW, cooldown=DEFAULT_COOLDOWN,
                 min_delta=DEFAULT_MIN_DELTA):
        if mode not in MODES:
            raise ValueError(f"Unknown best-checkpoint mode: {mode}")
        self.mode = mode
        self.window = max(2, min(8192, int(window)))
        self.cooldown = max(1, min(1_000_000, int(cooldown)))
        self.min_delta = max(0.0, min(1.0, float(min_delta)))
        self.values = deque(maxlen=self.window)
        self.total = 0.0
        self.best = None
        self.step = None
        self.epoch = None
        self.seg = None
        self.last_training_step = None
        self.clock_offset = 0
        self.cooldown_step = None

    def clear_training_window(self):
        self.values.clear()
        self.total = 0.0
        self.last_training_step = None

    def clock(self, step):
        return int(step) + self.clock_offset

    def cooldown_elapsed(self, step):
        return self.cooldown_step is None or self.clock(step) - self.cooldown_step >= self.cooldown

    def _candidate(self, score, step, seg=None):
        score, step = float(score), int(step)
        if not math.isfinite(score) or score < 0:
            return None
        if self.mode == "validation" and self.best is not None and seg != self.seg:
            # Different fixed images, captions or noise parameters make scores incomparable.
            self.best, self.step, self.epoch, self.cooldown_step = None, None, None, None
        if self.best is not None:
            if score >= self.best * (1.0 - self.min_delta):
                return None
            if not self.cooldown_elapsed(step):
                return None
        return score

    def training(self, loss, step, *, ready=True):
        """One completed batch; return a savable moving-average loss at optimizer boundaries."""
        if self.mode != "train":
            return None
        try:
            loss = float(loss)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(loss) or loss < 0:
            return None
        if len(self.values) == self.window:
            self.total -= self.values[0]
        self.values.append(loss)
        self.total += loss
        self.last_training_step = int(step)
        return self.training_candidate(step) if ready else None

    def training_candidate(self, step):
        """Evaluate the recorded window at an actual completed optimizer update."""
        if (self.mode != "train" or len(self.values) != self.window
                or self.last_training_step != int(step)):
            return None
        return self._candidate(self.total / len(self.values), step)

    def validation(self, loss, step, *, seg=0):
        if self.mode != "validation":
            return None
        return self._candidate(loss, step, seg=seg)

    def saved(self, score, step, epoch, *, seg=None, cooldown_step=None):
        """Call only after the safetensors write and atomic rename both succeed."""
        self.best = float(score)
        self.step = int(step)
        self.cooldown_step = self.clock(step) if cooldown_step is None else int(cooldown_step)
        self.epoch = int(epoch)
        self.seg = seg

    def snapshot(self):
        return {"version": 1, "mode": self.mode, "score": self.best, "step": self.step,
                "epoch": self.epoch, "seg": self.seg, "cooldown_step": self.cooldown_step, "window": self.window,
                "cooldown": self.cooldown, "min_delta": self.min_delta}

    def restore(self, path, *, checkpoint_exists, run_id=None):
        """A resume can pick up its previous best without discarding the already saved LoRA."""
        if not checkpoint_exists:
            return False
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict) or d.get("version") != 1 or d.get("mode") != self.mode:
                return False
            if run_id is not None and d.get("run_id") != run_id:
                return False
            if (self.mode == "train" and
                    (int(d.get("window")) != self.window or int(d.get("cooldown")) != self.cooldown)):
                return False
            score, step, epoch = float(d["score"]), int(d["step"]), int(d["epoch"])
            cooldown_step = d.get("cooldown_step", step)
            if (not math.isfinite(score) or score < 0 or step < 0 or epoch < 0
                    or type(cooldown_step) is not int or cooldown_step < 0):
                return False
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return False
        self.saved(score, step, epoch, seg=d.get("seg"), cooldown_step=cooldown_step)
        return True


def save_snapshot(path, data):
    """Write metadata only after the checkpoint is safely installed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def checkpoint_path(legacy_path, step, run_id=None):
    """Use the same seven-digit step convention as Save Now."""
    stem, ext = os.path.splitext(os.fspath(legacy_path))
    if ext != ".safetensors" or type(step) is not int or step < 0:
        raise ValueError("Invalid best checkpoint path or step")
    if run_id is not None:
        import hashlib
        stem += "-run" + hashlib.sha256(str(run_id).encode()).hexdigest()[:16]
    return f"{stem}-step{step:07d}{ext}"


def run_metadata_path(meta_path, run_id):
    """A run owns its own sidecar, even when output name and directory match."""
    if run_id is None:
        return os.fspath(meta_path)
    import hashlib
    stem, ext = os.path.splitext(os.fspath(meta_path))
    return stem + "-run" + hashlib.sha256(str(run_id).encode()).hexdigest()[:16] + ext


def existing_run_metadata(meta_path, run_id):
    """Read the new sidecar first; old shared metadata requires an owner match."""
    owned = run_metadata_path(meta_path, run_id)
    return owned if os.path.exists(owned) else os.fspath(meta_path)


def previous_checkpoint(legacy_path, meta_path, mode, *, run_id=None):
    """Resolve only the file identified by this mode's metadata, never glob-delete.

    Older sidecars had no filename and used the fixed legacy name. New sidecars
    bind the exact step-tagged basename; do not fall back if that file is missing.
    """
    try:
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("mode") != mode:
            return None
        if run_id is not None and data.get("run_id") != run_id:
            return None
        named = checkpoint_path(legacy_path, data.get("file_step", data["step"]), data.get("run_id"))
        if "checkpoint_filename" in data:
            if data["checkpoint_filename"] != os.path.basename(named):
                return None
            path = named
        else:
            path = legacy_path
        return os.fspath(path) if os.path.isfile(path) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def retained_checkpoint(folder, name, mode, *, run_id=None):
    """Read a single committed sidecar and verify its exact retained file.

    Read-only UI metadata; never select a candidate by loss or scan the directory.
    A failed metadata publication cannot move the displayed marker.
    """
    mode = {"Smoothed training loss": "train", "Fixed validation loss": "validation",
            "train": "train", "validation": "validation"}.get(str(mode))
    if not folder or not name or os.path.basename(name) != name or mode is None:
        return None
    suffix = "train" if mode == "train" else "val"
    legacy = os.path.join(folder, f"{name}-best-{suffix}.safetensors")
    meta = existing_run_metadata(os.path.join(folder, f".{name}-best-{suffix}.json"), run_id)
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("mode") != mode:
            return None
        if run_id is not None and data.get("run_id") != run_id:
            return None
        step, epoch, score = data["step"], data["epoch"], data["score"]
        if (type(step) is not int or step < 0 or type(epoch) is not int or epoch < 0
                or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
            return None
        named = checkpoint_path(legacy, data.get("file_step", step), data.get("run_id"))
        if "checkpoint_filename" in data:
            if data["checkpoint_filename"] != os.path.basename(named):
                return None
            path = named
        else:
            path = legacy
        if not os.path.isfile(path):
            return None
        return {"mode": mode, "step": step, "epoch": epoch, "score": score,
                "filename": os.path.basename(path)}
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def install_checkpoint(path, write):
    """Keep the prior checkpoint untouched if the new LoRA write fails."""
    tmp = path + ".tmp.safetensors"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def publish(tracker, legacy_path, meta_path, *, score, step, epoch, seg, run_id, write):
    """Publish a new, independently named checkpoint, then commit its score.
    A failed metadata write leaves both the prior file and tracker intact.
    """
    # The file sequence follows the monotonic clock; the marker retains the real graph step.
    clock_step = tracker.clock(step)
    path = checkpoint_path(legacy_path, clock_step, run_id)
    previous = previous_checkpoint(legacy_path, meta_path, tracker.mode, run_id=run_id)
    if previous == path:
        raise RuntimeError("Best checkpoint already committed at this run/step")
    install_checkpoint(path, write)
    snapshot = {**tracker.snapshot(), "score": float(score), "step": int(step),
                "epoch": int(epoch), "seg": seg, "run_id": run_id,
                "cooldown_step": clock_step, "file_step": clock_step,
                "checkpoint_filename": os.path.basename(path)}
    try:
        save_snapshot(meta_path, snapshot)
    except OSError:
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    tracker.saved(score, step, epoch, seg=seg)
    return path
