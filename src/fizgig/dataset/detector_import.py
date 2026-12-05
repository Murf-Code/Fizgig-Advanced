"""Convert user-selected local YOLO .pt files without modifying the originals."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import uuid

from fizgig.dataset import detectors, watermark_install

_lock = threading.Lock()
_state = {"id": "", "state": "idle", "message": ""}
MAX_BYTES = 512 * 1024 * 1024


def status():
    with _lock:
        return {**_state, "history": list(_state.get("history", []))}


def _set(**changes):
    with _lock:
        message = changes.get("message")
        if message and message != _state.get("message"):
            _state.setdefault("history", []).append(message)
        _state.update(changes)


def settings_for(target, path, name=""):
    if not isinstance(target, dict):
        raise ValueError("Choose a detector destination.")
    kind = target.get("type")
    if kind == "face":
        return {"yolo_model": str(path)}
    if kind == "builtin":
        key = target.get("key")
        if not isinstance(key, str) or key not in detectors.MODELS:
            raise ValueError("Unknown built-in detector.")
        return {"detectors": {key: str(path)}, "detector_on": {key: True}}
    if kind == "custom" and target.get("kind") in ("body", "watermark"):
        return {"detector_add": {"path": str(path), "label": str(target.get("label") or name).strip()[:60],
                                 "kind": target["kind"]}}
    raise ValueError("Unknown detector destination.")


def _validate_face(path):
    from fizgig.face_utils import YoloOnnxBackend
    try:
        model = YoloOnnxBackend(str(path))
        model.cache_session = False
        model.load()
        if not model.names or not model.class_ids:
            raise ValueError("No supported face class")
    except Exception:
        raise watermark_install.InstallError("The converted model has no usable face class or cannot run in Fizgig.") from None


def convert(source, target, register):
    root = Path(detectors.models_dir()) / "imported"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".detector-convert-", dir=root) as td:
        tmp = Path(td)
        pt = tmp / "source.pt"
        out = tmp / "converted.onnx"
        _set(message="Copying source model")
        digest = hashlib.sha256()
        with source.open("rb") as inp, pt.open("wb") as copy:
            done = 0
            while True:
                chunk = inp.read(1024 * 1024)
                if not chunk:
                    break
                done += len(chunk)
                if done > MAX_BYTES:
                    raise watermark_install.InstallError("Detector exceeds the 512 MiB import limit.")
                copy.write(chunk)
                digest.update(chunk)
        if not done:
            raise watermark_install.InstallError("The detector file is empty.")
        # Content address includes the export recipe revision. Same weights reuse the same ONNX,
        # even if the source was renamed or uploaded twice.
        dest = root / ("yolo640-v1-" + digest.hexdigest() + ".onnx")
        reused = dest.is_file() and detectors.usable(str(dest))
        if dest.exists() and not reused:
            # Never overwrite a possibly registered corrupt file.
            dest = root / ("yolo640-v1-" + digest.hexdigest() + "-" + uuid.uuid4().hex + ".onnx")
        if not reused:
            _set(message="Converting to ONNX (first conversion installs temporary dependencies)")
            watermark_install._convert("custom", pt, out, tmp)
        candidate = dest if reused else out
        if target["type"] == "face":
            _set(message="Validating face detector")
            _validate_face(candidate)
        _set(message="Registering existing conversion" if reused else "Registering converted detector")
        if not reused:
            os.replace(out, dest)
        try:
            register(settings_for(target, dest, target.get("source_name") or source.stem))
        except Exception:
            if not reused:
                dest.unlink(missing_ok=True)
            raise
    return dest


def start(path, target, register):
    settings_for(target, "")
    target = dict(target)
    try:
        source = Path(str(path or "").strip().strip('"')).resolve(strict=True)
        if not source.is_file() or source.suffix.lower() != ".pt" or not 0 < source.stat().st_size <= MAX_BYTES:
            raise ValueError()
    except (OSError, ValueError):
        raise ValueError("Choose an existing, non-empty .pt detector up to 512 MiB.") from None
    with watermark_install.start_lock:
        from fizgig.web import prep_jobs
        if prep_jobs.busy():
            raise ValueError("Wait for the current Image Prep job to finish.")
        if watermark_install.status()["state"] == "running":
            raise ValueError("Wait for the watermark detector installation to finish.")
        with _lock:
            if _state["state"] == "running":
                raise ValueError("Another detector conversion is already running.")
            job_id = uuid.uuid4().hex
            _state.update(id=job_id, state="running", message="Preparing detector conversion",
                          history=["Preparing detector conversion"])

    def work():
        try:
            convert(source, target, register)
            _set(state="done", message="Detector converted and registered. Original file preserved.")
        except watermark_install.InstallError as exc:
            _set(state="failed", message=str(exc))
        except Exception:
            _set(state="failed", message="Detector conversion or registration failed. Check the model, disk space and internet access.")

    try:
        threading.Thread(target=work, name="detector-import", daemon=True).start()
    except Exception:
        _set(state="failed", message="Could not start detector conversion.")
        raise ValueError("Could not start detector conversion.") from None
    return {"id": job_id, "state": "running"}
