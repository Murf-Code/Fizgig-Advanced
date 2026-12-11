"""Opt-in installation of the two built-in Civitai watermark detectors.

Only fixed, documented model versions may be fetched. The provider's scan results
and SHA256 are checked before the existing isolated-environment converter runs.
A .pt is executable pickle, not a safe tensor format: consent is required, and
the conversion environment is not a security sandbox.
"""
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.parse import urljoin, urlsplit

from fizgig.dataset import detectors

VERSIONS = {"watermark": (311866, 350000), "nsfw_watermark": (311869, 350003)}
ORIGIN = "https://civitai.com"
MAX_BYTES = 512 * 1024 * 1024
_lock = threading.Lock()
# Serialize the check-and-reserve transition for both detector job types.
start_lock = threading.RLock()
_state = {"state": "idle", "message": "", "done": 0, "total": 0}


class InstallError(ValueError):
    """Expected, safe-to-display installation error. Never include upstream URLs or credentials."""


def status():
    with _lock:
        return {**_state, "history": list(_state.get("history", []))}


def _progress(**changes):
    with _lock:
        message = changes.get("message")
        if message and message != _state.get("message"):
            _state.setdefault("history", []).append(message)
        _state.update(changes)


def info():
    rows = [m for m in detectors.info() if m["kind"] == "watermark"]
    for m in rows:
        m["usable"] = bool(m["installed"] and detectors.usable(detectors.model_path(m["key"])))
    return {"models": [{"key": m["key"], "label": m["label"], "installed": m["installed"],
                        "on": m["on"], "usable": m["usable"], "custom": m["custom"], "page": m["page"]} for m in rows],
            "ready": any(m["usable"] and m["on"] for m in rows), "fetch": status()}


def _request(session, url, token, *, stream=False, redirects=False):
    # Keep the API key on the exact Civitai origin, never on signed CDN redirects.
    for _ in range(6):
        try:
            u = urlsplit(url)
            host = u.hostname or ""
            allowed = host in ("civitai.com", "b2.civitai.com") or (
                host.endswith(".r2.cloudflarestorage.com") and not host.startswith("."))
            if (u.scheme != "https" or not allowed or u.username or u.password
                    or u.port not in (None, 443) or u.fragment):
                raise InstallError("Civitai returned an unsafe or unsupported download URL. Use a trusted local ONNX if necessary.")
        except ValueError as e:
            if isinstance(e, InstallError):
                raise
            raise InstallError("Civitai returned an invalid download URL.") from None
        headers = {"Authorization": "Bearer " + token} if token and u.netloc == "civitai.com" else {}
        response = session.get(url, headers=headers, stream=stream, timeout=(15, 60), allow_redirects=False)
        if response.is_redirect:
            next_url = urljoin(url, response.headers.get("Location", ""))
            response.close()
            if not redirects:
                raise InstallError("Unexpected redirect while reading Civitai model metadata.")
            url = next_url
            continue
        if response.status_code in (401, 403):
            response.close()
            raise InstallError("Civitai denied access. Sign in, check the model's access terms, and enter a valid API key.")
        if response.status_code != 200:
            code = response.status_code
            response.close()
            raise InstallError(f"Civitai download returned HTTP {code}. Check the model page and try again.")
        return response
    raise InstallError("Too many Civitai download redirects.")


def _file(metadata, key):
    model_id, version = VERSIONS[key]
    if metadata.get("id") != version or metadata.get("modelId") != model_id:
        raise InstallError("Civitai returned the wrong model version.")
    candidates = [f for f in metadata.get("files", []) if f.get("type") == "Model"
                  and str(f.get("name", "")).lower().endswith(".pt")]
    primary = [f for f in candidates if f.get("primary")]
    files = primary or candidates
    if len(files) != 1:
        raise InstallError("Cannot identify the exact detector .pt in the Civitai version.")
    f = files[0]
    digest = str((f.get("hashes") or {}).get("SHA256") or "").lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise InstallError("Civitai did not provide a SHA256 for this detector.")
    if any(str(f.get(k) or "").lower() != "success" for k in ("pickleScanResult", "virusScanResult")):
        raise InstallError("Civitai has not confirmed both safety scans for this .pt. Automatic conversion is blocked.")
    url = str(f.get("downloadUrl") or "")
    u = urlsplit(url)
    if u.scheme != "https" or u.netloc != "civitai.com" or u.path != f"/api/download/models/{version}":
        raise InstallError("Unexpected Civitai detector download endpoint.")
    return url, digest


def _download(session, key, token, dest):
    version = VERSIONS[key][1]
    with _request(session, f"{ORIGIN}/api/v1/model-versions/{version}", token) as response:
        metadata = response.json()
    url, expected = _file(metadata, key)
    digest = hashlib.sha256()
    done = 0
    with _request(session, url, token, stream=True, redirects=True) as response:
        total = int(response.headers.get("Content-Length") or 0)
        if total > MAX_BYTES:
            raise InstallError("The detector download is unexpectedly large.")
        _progress(done=0, total=total)
        with open(dest, "wb") as out:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                done += len(chunk)
                if done > MAX_BYTES:
                    raise InstallError("The detector download exceeds the size limit.")
                out.write(chunk)
                digest.update(chunk)
                _progress(done=done)
    if not done or (total and done != total) or digest.hexdigest() != expected:
        raise InstallError("Downloaded detector failed size or SHA256 verification.")


def _converter_process_options():
    # A dedicated process group on POSIX keeps pip/export grandchildren with the converter.
    return ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
            else {"start_new_session": True})


def _terminate_converter(proc):
    """Terminate the converter tree before waiting or removing its temporary directory."""
    try:
        if os.name == "nt":
            # Use the system executable, not an untrusted PATH entry.
            taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
            result = subprocess.run([taskkill, "/PID", str(proc.pid), "/T", "/F"],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
                                    timeout=15, check=False)
            if result.returncode and proc.poll() is None:
                raise OSError("Could not terminate converter process tree")
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        # Reap the parent even if tree termination failed.
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)


def _convert(key, pt, out, tmp):
    root = Path(__file__).resolve().parents[3]
    # Separate converter venv from both the app and any manual conversion.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("CIVITAI")}
    env.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp), CUDA_VISIBLE_DEVICES="")
    # Only report fixed stage codes, never raw pip output, paths or credentials.
    from fizgig.dataset import detector_import
    progress = detector_import._set if key == "custom" else _progress
    stage_file = tmp / "conversion-progress.txt"
    stage_file.unlink(missing_ok=True)
    env["FIZGIG_CONVERTER_PROGRESS"] = str(stage_file)
    stages = {"environment": "Creating temporary Python environment",
              "dependencies": "Installing conversion dependencies (Ultralytics and ONNX)",
              "reuse_environment": "Using existing temporary conversion environment",
              "export": "Exporting YOLO model to ONNX",
              "exported": "ONNX export completed"}
    seen = 0

    def read_progress():
        nonlocal seen
        try:
            raw = stage_file.read_text(encoding="ascii")
            # The worker may be in the middle of appending a stage. Do not consume partial lines.
            lines = raw.split("\n")[:-1]
        except (OSError, UnicodeError):
            return
        for code in lines[seen:]:
            if code in stages:
                progress(message=stages[code])
        seen = len(lines)

    try:
        with subprocess.Popen([sys.executable, str(root / "tools" / "convert_detector_to_onnx.py"),
                               key, str(pt), "--out", str(out), "--keep-venv"],
                              cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              **_converter_process_options()) as proc:
            deadline = time.monotonic() + 1200
            while True:
                read_progress()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_converter(proc)
                    raise subprocess.TimeoutExpired(proc.args, 1200)
                try:
                    code = proc.wait(timeout=min(1, remaining))
                    read_progress()
                    break
                except subprocess.TimeoutExpired:
                    continue
            if code:
                raise subprocess.CalledProcessError(code, proc.args)
    except (OSError, subprocess.SubprocessError):
        raise InstallError("ONNX conversion failed. Check disk space and internet access, then retry.") from None
    progress(message="Validating converted ONNX")
    if not out.is_file() or not out.stat().st_size or not detectors.usable(str(out)):
        raise InstallError("The converted ONNX could not be loaded by Fizgig.")


def _install(key, token, activate, tmp):
    import requests
    model = detectors.MODELS[key]
    existing = detectors.model_path(key)
    if existing:
        if detectors.load(key, existing) is None:
            raise InstallError("The existing ONNX is unreadable. Choose a valid model or move the invalid file aside.")
        activate(key, False)
        return
    pt = tmp / (key + ".pt")
    out = tmp / model["file"]
    _progress(message="Downloading " + model["label"], done=0, total=0)
    with requests.Session() as session:
        _download(session, key, token, pt)
    _progress(message="Converting " + model["label"] + " to ONNX (first conversion installs dependencies)",
              done=0, total=0)
    _convert(key, pt, out, tmp)
    dest = Path(detectors.models_dir()) / model["file"]
    # Never expose an incomplete model or overwrite an existing detector.
    if dest.exists():
        if detectors.load(key, str(dest)) is None:
            raise InstallError("An existing ONNX file is unreadable. Move it aside or choose another file.")
    else:
        os.replace(out, dest)
    _progress(message="Registering " + model["label"])
    activate(key, True)


def start(token, confirmed, activate):
    """Launch one user-approved install; successful models stay installed on partial failure."""
    token = str(token or os.environ.get("CIVITAI_API_TOKEN") or os.environ.get("CIVITAI_API_KEY") or "").strip()
    if len(token) > 4096 or "\n" in token or "\r" in token:
        raise InstallError("Invalid Civitai API key.")
    if any(not detectors.model_path(k) for k in VERSIONS) and confirmed is not True:
        raise InstallError("Confirm the source and .pt conversion risks before downloading.")
    from fizgig.dataset import detector_import
    with start_lock:
        from fizgig.web import prep_jobs
        if prep_jobs.busy():
            raise InstallError("Wait for the current Image Prep job to finish.")
        if detector_import.status()["state"] == "running":
            raise InstallError("Wait for the current detector conversion to finish.")
        with _lock:
            if _state["state"] == "running":
                raise InstallError("Watermark detector installation is already running.")
            _state.update(id=uuid.uuid4().hex, state="running", message="Preparing watermark detectors",
                          done=0, total=0, history=["Preparing watermark detectors"])

    def work():
        errors = []
        try:
            os.makedirs(detectors.models_dir(), exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".watermark-install-", dir=detectors.models_dir()) as td:
                tmp = Path(td)
                for key in VERSIONS:
                    try:
                        _install(key, token, activate, tmp)
                    except InstallError as e:
                        errors.append(detectors.MODELS[key]["label"] + ": " + str(e))
                    except Exception:
                        # Do not expose URLs, tokens, request exceptions or child-process output.
                        errors.append(detectors.MODELS[key]["label"] + ": download or installation failed. Check access and retry.")
        except Exception:
            errors.append("Could not prepare or clean the temporary installation folder.")
        _progress(state="failed" if errors else "done", message="; ".join(errors) if errors else
                  "Watermark detectors installed and enabled.", done=0, total=0)

    try:
        threading.Thread(target=work, name="watermark-install", daemon=True).start()
    except Exception:
        _progress(state="failed", message="Could not start detector installation.")
        raise InstallError("Could not start detector installation.") from None
    return status()
