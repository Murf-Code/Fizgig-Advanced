"""Fizgig's web UI server: the training workflow in a browser, for cloud GPU pods and headless machines.

Standard library only. The page is built from what Fizgig declares: every registered family's description and its
form (fizgig.families.form), so a new family, option or preset reaches the web UI with no change here. A run starts
through fizgig.families.launch, exactly as the desktop app starts it.

Access: on a pod (a password from --password, VNC_PASSWORD or FIZGIG_PASSWORD) it listens on every address and asks
for the password; without one it listens on localhost only. Either way every API call carries the page's session
token (in the served page, unreadable to other sites) and a localhost server checks the Host header, so a web page
elsewhere cannot drive it.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from fizgig.dataset.masks import is_mask_file, mask_for_stem, indexed_sub_masks
from fizgig.families import form, launch
from fizgig.krea2.resolution_staging import schedule as resolution_schedule, total_epochs
from fizgig.families.registry import get as get_family, training_families
from fizgig.web import captions, history, oom, push_notifications
from fizgig.web import queue as webqueue
from fizgig.web import prep_jobs
from fizgig.families import refmod
from fizgig.web import studio
from fizgig.web.port import PORT_DEFAULT, PORT_WALK, listening, on_pod, on_runpod, on_vast, saved_port
from fizgig.web.schema import get_schema, initial_schema, warm_startup_schema, arm_startup_schema
from fizgig import startup_profile
from fizgig.krea2.generation_attention import preference_available as sageattention_option

logger = logging.getLogger("fizgig.web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from fizgig.user_data import user_file  # noqa: E402  (Fizgig's own files: user_data/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
from fizgig import user_data  # noqa: E402
PREFS_FILE = user_data.PREFS_FILE
STATE_FILE = user_file("web_state.json")      # the web UI's own memory (git-ignored)
DATASET_DIR = user_file("dataset")          # each run's dataset TOML (written at Start)
OUTPUT_DEFAULT = os.path.join(BASE_DIR, "output_loras")
from fizgig.dataset.picture_formats import training_extensions

_TRAINING_PICTURES = set(training_extensions())
MEDIA = _TRAINING_PICTURES | {".gif", ".wav", ".mp3", ".flac", ".m4a", ".mp4", ".webm"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}

TOKEN = secrets.token_urlsafe(24)       # this server's session token, placed in the page it serves
_SESSION_KEY = [""]          # the logins' key, kept in prefs.json so a login outlives a restart; Log out everywhere
                             # replaces it

_lock = threading.Lock()
_login_lock = threading.Lock()
_caption_scan_lock = threading.Lock()
_caption_scans = {}  # unique client scan ID -> cooperative cancellation event
# Open on your phone: one-time passes in the QR code -> when made. Each opens the page logged in once, for a minute.
_phone_passes: dict = {}
PHONE_PASS_SECONDS = 60


def _phone_pass_new() -> str:
    now = time.time()
    with _login_lock:
        for k in [k for k, t in _phone_passes.items() if now - t > PHONE_PASS_SECONDS]:
            del _phone_passes[k]
        p = secrets.token_urlsafe(18)
        _phone_passes[p] = now
        return p


def _phone_pass_take(p) -> bool:
    """True once for a pass made in the last minute; it is gone after."""
    with _login_lock:
        t = _phone_passes.pop(p, None)
    return t is not None and time.time() - t <= PHONE_PASS_SECONDS


_login_fails: dict = {}    # client address -> (wrong guesses, locked until, last miss)
_run = {"proc": None, "state": "idle", "stage": "", "lora": "", "output_dir": "", "family": "", "values": {},
        "image_folder": "", "pause": False, "save_stop": False, "save_stop_note": "",
        "early_stop": "", "first_stage_pending": False, "stop_before_spawn": False}
_log: list[tuple[int, str]] = []        # (line number, text), the last 5000
_log_n = [0]
_log_event = threading.Condition(_lock)
LOGS_DIR = user_file("logs")            # each run's log as a file too (the console's only lasts until a restart)
LOGS_KEPT = 20
_run_log = {"file": None, "path": "", "bar_at": 0.0}
_BAR = re.compile(r"\d+%\|")             # a progress bar's redraw: one a minute in the file, and its 100%
_stats = {"vram": [0, 0], "ram": [0, 0], "vram_peak": 0, "ram_peak": 0, "device_name": "GPU"}


# no console window for helper commands: started from the desktop app the web UI has none, so each
# nvidia-smi / taskkill would flash one up on Windows
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _min_face(v):
    """Image Prep's Min face width (px): a number 0 or more, else the default."""
    from fizgig.dataset.prep import MIN_FACE_PX
    try:
        return max(0, int(float(v)))
    except (TypeError, ValueError):
        return MIN_FACE_PX


# ---- hardware meters (as the desktop status bar) ---------------------------------------------------------------
def _rocm_launch() -> bool:
    """True only on the AMD launcher path. NVIDIA Launch Fizgig.bat must never enter the AMD VRAM reader."""
    return os.environ.get("FIZGIG_GPU_BACKEND", "").lower() == "rocm"


def _amd_gpu_row():
    """One synthetic GPU row from the ROCm VRAM reader (#188). Never imports torch / HIP."""
    if not _rocm_launch():
        return None
    try:
        from fizgig.utils.vram_monitor import amd_gpu_name, read_amd_gpu_vram
        hit = read_amd_gpu_vram()
        if not hit:
            return None
        used_b, total_b = hit
        if total_b <= 0:
            return None
        return {"index": 0, "name": amd_gpu_name() or "AMD GPU",
                "total_gb": total_b / 2 ** 30, "used_gb": max(0, used_b) / 2 ** 30,
                "uuid": "", "util": None, "temp": None, "power": None, "power_limit": None}
    except Exception:
        return None


def _has_nvidia(rows=None):
    """An NVIDIA card on this machine (nvidia-smi lists one; ROCm's AMD fallback rows don't count)."""
    try:
        return any("nvidia" in str(g.get("name") or "").lower() or str(g.get("uuid") or "").startswith("GPU-")
                   for g in (list_gpus() if rows is None else rows))
    except Exception:
        return False


def list_gpus():
    """[{index, name, total_gb, used_gb, uuid}] from nvidia-smi (unchanged). On ROCm launch only, AMD fallback (#188)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,uuid,utilization.gpu,"
                              "temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=4, **_NO_WINDOW)

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None
        rows = []
        for line in out.stdout.strip().splitlines():
            i, n, t, u, uid, *more = [x.strip() for x in line.split(",")]
            util, temp, pw, pl = (more + [""] * 4)[:4]
            rows.append({"index": int(i), "name": n, "total_gb": int(t) / 1024, "used_gb": int(u) / 1024,
                         "uuid": uid, "util": num(util), "temp": num(temp), "power": num(pw), "power_limit": num(pl)})
        if rows:
            return rows
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    row = _amd_gpu_row()
    return [row] if row else []


_CARD_GB = {}


def _card_total_gb(prefs):
    """The training card's size in GiB (Preferences' cuda_device, else the first), kept 5 minutes - the Training tab
    asks on every change and the card doesn't change. None when there's no GPU to read."""
    want = str((prefs or {}).get("cuda_device") or "")
    hit = _CARD_GB.get(want)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    row = _chosen_gpu(list_gpus(), want)
    total = row["total_gb"] if row else None
    _CARD_GB[want] = (time.time(), total)
    return total


def _chosen_gpu(rows, want):
    """The row for Preferences' cuda_device (an index or a GPU-… uuid), else the first card."""
    want = str(want or os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    for r in rows:
        if want and (want == str(r["index"]) or want == r["uuid"]):
            return r
    return rows[0] if rows else None


def _poll_stats_loop():
    try:
        import psutil
    except ImportError:
        psutil = None
    nvml = None
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml = pynvml
    except Exception:
        pass
    while True:
        vu = vt = 0
        name = "GPU"
        extra = {}
        want = str(os.environ.get("CUDA_VISIBLE_DEVICES") or load_prefs().get("cuda_device") or "").split(",")[0]
        want = want.strip()
        try:
            if nvml is not None:
                h = (nvml.nvmlDeviceGetHandleByUUID(want) if want.startswith("GPU-") else
                     nvml.nvmlDeviceGetHandleByIndex(int(want) if want.isdigit() else 0))
                m = nvml.nvmlDeviceGetMemoryInfo(h)
                vu, vt = int(m.used), int(m.total)
                name = nvml.nvmlDeviceGetName(h)
                name = name.decode("utf-8", "ignore") if isinstance(name, bytes) else name
        except Exception:
            pass
        if not vt:                                   # no pynvml: nvidia-smi, as the desktop status bar falls back
            r = _chosen_gpu(list_gpus(), want)
            if r:
                name, vu, vt = r["name"], int(r["used_gb"] * 2 ** 30), int(r["total_gb"] * 2 ** 30)
                extra = {k: r.get(k) for k in ("util", "temp", "power", "power_limit") if r.get(k) is not None}
        # ROCm launch only - never typeperf/amd-smi on the NVIDIA path even if nvidia-smi is missing (#188).
        if not vt and _rocm_launch():
            try:
                from fizgig.utils.vram_monitor import amd_gpu_name, read_amd_gpu_vram
                hit = read_amd_gpu_vram()
                if hit:
                    vu, vt = int(hit[0]), int(hit[1])
                    name = amd_gpu_name() or name
            except Exception:
                pass
        ru = rt = 0
        if psutil is not None:
            vm = psutil.virtual_memory()
            ru, rt = vm.total - vm.available, vm.total
        with _lock:
            _stats.update(vram=[vu, vt], ram=[ru, rt], device_name=name, vram_peak=max(_stats["vram_peak"], vu),
                          ram_peak=max(_stats["ram_peak"], ru), **extra)
            mine = {"running": _run["proc"] is not None and _run["proc"].poll() is None, "state": _run["state"],
                    "lora": _run["lora"], "output_dir": _run["output_dir"]}
        time.sleep(1.0)


def _poll_shared_gpu_loop():
    # Independent, lower-rate WDDM read: never delays dedicated GPU/RAM polling.
    from fizgig.utils.shared_gpu_memory import read_windows_shared_bytes
    while True:
        with _lock:
            started = _run.get("started_at")
        value = read_windows_shared_bytes()
        with _lock:
            _stats["shared_gpu_bytes"] = value
            if value is not None and started == _run.get("started_at"):
                _stats["shared_gpu_peak_bytes"] = max(_stats.get("shared_gpu_peak_bytes") or 0, value)
        time.sleep(5.0)


def _side_extras() -> dict:
    """The sidebar's monitor beyond the GPU: the drive LoRAs are saved to (the run's, else the output folder in
    Preferences), the jobs going in the background (captions, a model download, Image Prep, the Profiler, an
    extraction) and what is loaded on the GPU now (training, Studio, the caption model, a helper's previews)."""
    with _lock:
        out_dir = _run["output_dir"] or ""
        training = _run["lora"] if _run["proc"] is not None and _run["proc"].poll() is None else ""
    disk = None
    try:
        d = out_dir if out_dir and os.path.isdir(out_dir) else default_output_dir()
        while d and not os.path.isdir(d):        # a folder not made yet: the drive it would be on
            up = os.path.dirname(d)
            d = "" if up == d else up
        u = shutil.disk_usage(d or BASE_DIR)
        mount = os.path.abspath(d or BASE_DIR)     # off Windows: the mount point (/workspace), not the whole path
        while not os.path.ismount(mount) and os.path.dirname(mount) != mount:
            mount = os.path.dirname(mount)
        disk = {"used": u.used, "total": u.total, "free": u.free, "where": os.path.splitdrive(d)[0] or mount,
                "path": d}
    except OSError:
        pass
    jobs, loaded = [], []
    try:
        c = captions.status()
        if c["state"] in ("loading", "running", "translating"):
            jobs.append({"what": "Translating captions" if c["state"] == "translating" else
                         f"Downloading {c.get('model') or 'the caption model'}" if c["state"] == "loading"
                         and c.get("phase") == "downloading" else
                         f"Loading {c.get('model') or 'the caption model'}" if c["state"] == "loading" else "Captioning",
                         "done": c.get("done") or 0, "total": c.get("total") or 0, "tab": "captions"})
        if c.get("loaded"):
            loaded.append({"what": "Caption model", "name": c.get("model") or "", "tab": "captions"})
    except Exception:
        pass
    with _lock:
        f = {k: _fetch.get(k) for k in ("state", "file", "done", "total")}
        fp = _fetch["proc"]
    if fp is not None and fp.poll() is None:
        jobs.append({"what": "Downloading " + (os.path.basename(f.get("file") or "") or "models"),
                     "done": f.get("done") or 0, "total": f.get("total") or 0, "tab": "prefs"})
    try:
        from fizgig.web import prep_jobs
        if prep_jobs.busy():
            ps = prep_jobs.status()
            pp = ps.get("progress", {})
            done = (pp.get("offset") or 0) + (pp.get("done") or 0)
            total = ((pp.get("offset") or 0) + pp["total"] + (pp.get("extra") or 0)
                     if pp.get("total") is not None else 0)
            jobs.append({"what": "Image Prep", "done": done if ps["state"] == "running" else 0,
                         "total": total if ps["state"] == "running" else 0, "tab": "prep"})
        from fizgig.dataset import watermark_install
        wf = watermark_install.status()
        if wf["state"] == "running":
            jobs.append({"what": "Watermark detectors", "done": wf["done"], "total": wf["total"], "tab": "prep"})
        from fizgig.dataset import detector_import
        if detector_import.status()["state"] == "running":
            jobs.append({"what": "YOLO detector conversion", "done": 0, "total": 0, "tab": "prep"})
    except Exception:
        pass
    try:
        from fizgig.web import tools
        for kind, tab, what in (("profile", "profiler", "Profiling"), ("extract", "extract", "Extracting")):
            t = tools.status(kind)
            if t["state"] == "running":
                p = t.get("progress") or [0, 0]
                jobs.append({"what": t.get("text") or what, "done": p[0], "total": p[1], "tab": tab})
    except Exception:
        pass
    if training:
        loaded.append({"what": "Training", "name": training, "tab": "training"})
    try:
        st = studio.status()
        if st.get("state") in ("loading", "ready"):
            desc = get_family(st.get("family") or "")
            loaded.append({"what": "Studio", "name": desc.display_name if desc else st.get("family") or "",
                           "tab": "studio"})
    except Exception:
        pass
    try:
        from fizgig.web import helpers
        w = helpers._worker_state()
        if w.get("state") in ("loading", "ready", "rendering"):
            loaded.append({"what": "Previews for another computer", "name": "", "tab": "helpers"})
    except Exception:
        pass
    return {"disk": disk, "jobs": jobs, "loaded": loaded}


def append_log(text: str):
    with _lock:
        _log_n[0] += 1
        _log.append((_log_n[0], text))
        del _log[:-5000]
        _log_event.notify_all()
        f = _run_log["file"]
        if f is None or text == LOG_CLEAR:
            return
        if _BAR.search(text) and "100%|" not in text and not any(tag in text for tag in ("[geometry-", "[soap-final-")):
            if time.time() - _run_log["bar_at"] < 60:
                return
            _run_log["bar_at"] = time.time()
        try:
            f.write(text)
            f.flush()
        except (OSError, ValueError):
            _run_log["file"] = None


def _open_run_log(lora):
    """A new run's log file, user_data/logs/<date>_<time>_<lora>.log; only the newest LOGS_KEPT are kept."""
    with _lock:
        if _run_log["file"] is not None:
            try:
                _run_log["file"].close()
            except OSError:
                pass
        _run_log.update(file=None, path="", bar_at=0.0)
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            name = re.sub(r"[^\w.-]+", "_", lora or "run")[:80]
            path = os.path.join(LOGS_DIR, f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{name}.log")
            # Rapid retries of the same name must never overwrite the previous diagnostic log.
            stem = path[:-4]
            suffix = 0
            while True:
                try:
                    handle = open(path, "x", encoding="utf-8")
                    break
                except FileExistsError:
                    suffix += 1
                    path = f"{stem}_{suffix}.log"
            _run_log.update(file=handle, path=path)
        except OSError:
            return
    for p in sorted((p for p in os.listdir(LOGS_DIR) if p.endswith(".log")), reverse=True)[LOGS_KEPT:]:
        try:
            os.remove(os.path.join(LOGS_DIR, p))
        except OSError:
            pass


def _log_where():
    """The line naming this run's log file, for a failure's message."""
    return f"Full log: {_run_log['path']}\n" if _run_log["path"] else ""


# ---- prefs and the web UI's own state ---------------------------------------------------------------------------
def _read_json(path) -> dict:
    if path in (PREFS_FILE, STATE_FILE, LAST_USED_FILE):
        return user_data.read_json(path, dict, {})
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path, data):
    if path in (PREFS_FILE, STATE_FILE, LAST_USED_FILE):
        return user_data.write_json(path, data)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# the desktop's DEFAULT_PREFS that aren't empty: a web-only install starts where the desktop app would
PREF_DEFAULTS = {"lora_output_dir": "output_loras", "profiles_dir": "user_data/profiles", "cache_dir": "user_data/cache",
                 "runpod_stop_when_done": "0", "inference_blocks_to_swap": "Auto (detect from GPU)",
                 "inference_int8": "1", "inference_sageattention": "0", "lan_discovery": "1", "update_check": "1", "blur_nsfw_samples": "0", "experimental_high_res_rehearsal": "0", **launch.RECLAIM_PREF_DEFAULTS}


LAST_USED_FILE = user_data.LAST_USED_FILE           # the training folder, each folder's trigger word


def load_last_used() -> dict:
    """The desktop's .last_used.json: the training folder both apps show (from an old key if that is all there is,
    as the desktop reads it) and each folder's trigger word."""
    d = _read_json(LAST_USED_FILE)
    if not d.get("image_folder"):
        for k in ("caption_folder", "dataset_image_dir", "image_prep_source"):
            if d.get(k):
                d["image_folder"] = d[k]
                break
    return d


def update_last_used(changes: dict):
    with _lock:
        d = _read_json(LAST_USED_FILE)
        d.update(changes)
        try:
            _write_json(LAST_USED_FILE, d)
        except OSError:
            pass


def _trigger_key(folder):
    return os.path.normcase(os.path.abspath(folder)) if str(folder or "").strip() else ""


def folder_trigger(folder) -> str:
    """The training folder's trigger word (one per folder, shared with the desktop's Captions tab)."""
    m = load_last_used().get("folder_triggers")
    return str((m if isinstance(m, dict) else {}).get(_trigger_key(folder), "") or "")


def subject_trigger(folder, ext=".txt") -> str:
    """A subject folder's trigger word: the one saved for it on the Captions tab, else the word its captions open
    with (a folder never opened on the Captions tab)."""
    from fizgig.families import multi_person as mp
    return folder_trigger(folder).rstrip(",").strip() or (mp.caption_trigger(folder, ext) if folder else "")


def set_folder_trigger(folder, word):
    k = _trigger_key(folder)
    if not k:
        return
    with _lock:
        d = _read_json(LAST_USED_FILE)
        m = d.get("folder_triggers") if isinstance(d.get("folder_triggers"), dict) else {}
        m[k] = str(word or "").strip()
        d["folder_triggers"] = m
        try:
            _write_json(LAST_USED_FILE, d)
        except OSError:
            pass


# the Preferences settings Reset to defaults puts back (the model files are never reset)
SETTING_PREFS = ("lora_output_dir", "profiles_dir", "cache_dir", "input_lora_dir", "input_ref_dir",
                 "inference_blocks_to_swap", "inference_int8", "inference_sageattention", "lan_discovery", "update_check", "blur_nsfw_samples", "experimental_high_res_rehearsal") + tuple(launch.RECLAIM_PREF_DEFAULTS)


def load_prefs() -> dict:
    p = {**PREF_DEFAULTS, **user_data.read_training_prefs(
        PREFS_FILE, default_margin=launch.RECLAIM_PREF_DEFAULTS["vram_margin_gb"])}
    # Normalize legacy bool strings so Preferences reflects the trainer's state (upstream f246dbe80).
    for key in ("send_only_block_swap", "pin_block_swap", "blur_nsfw_samples"):
        p[key] = "0" if str(p.get(key, "0")).strip().lower() in ("false", "0", "off", "no", "") else "1"
    return p


_skey_lock = threading.Lock()


def _session_key() -> str:
    with _skey_lock:
        if not _SESSION_KEY[0]:
            k = str(load_prefs().get("web_session_key") or "")
            if len(k) < 24:
                k = secrets.token_urlsafe(32)
                try:
                    update_prefs({"web_session_key": k})
                except OSError:
                    pass                     # a read-only folder: logins last until the server stops
            _SESSION_KEY[0] = k
        return _SESSION_KEY[0]


def sammask_words(text):
    """The Find this / Mask these box's phrases (sammask.split_words)."""
    from fizgig.dataset import sammask
    return sammask.split_words(text)


def _tagger_info():
    """Image Prep's Trim tags line: the WD tagger's folder ("" before the download) and how a download is going."""
    from fizgig.dataset import wd_tagger
    return wd_tagger.info(user_data.MODELS_DIR)


def _taggers_info():
    """Every Trim tags tagger (taggers.py) by id: its folder, download, size, names and default keep score."""
    from fizgig.dataset import taggers
    return taggers.info(user_data.MODELS_DIR)


def _sam_info():
    """The masks card's SAM 3.1 line: the downloaded file ("" before the download) and how a download is going."""
    from fizgig.dataset import sammask
    return {"path": sammask.find_model(user_data.MODELS_DIR), "fetch": sammask.fetch_state(user_data.MODELS_DIR),
            "gb": sammask.SIZE_GB, "drawn_words": sammask.DRAWN_WORDS}


def _rmbg_info():
    """The masks card's RMBG-3.0 line: each variant's file ("" before the download), what is still to fetch, how a
    download is going, and whether there's a GPU to run it on."""
    from fizgig.dataset import rmbgmask
    return rmbgmask.info(user_data.MODELS_DIR)


def _char_info():
    """The masks card's character finder line: the downloaded file ("" before the download) and how a download is
    going."""
    from fizgig.dataset import charmask
    return charmask.info(user_data.MODELS_DIR)


def update_prefs(changes: dict):
    """Only the given keys, read fresh and written atomically: the desktop app may be open on the same files."""
    with _lock:
        p = load_prefs()
        p.update(changes)
        _write_json(PREFS_FILE, p)


def _repair_model_links():
    """A Preferences row pointing at another model's file (Klein 9B's and Z-Image's VAEs, both once saved as
    ae.safetensors): moved to the right file, once at start (fetch_models.repair_links). Never stops the start."""
    try:
        from fizgig.scripts.fetch_models import repair_links
        with _lock:
            p = _read_json(PREFS_FILE)
            if p and repair_links(p, user_data.MODELS_DIR, log=lambda m: logger.info("[models]%s", m[1:])):
                _write_json(PREFS_FILE, p)
    except Exception as e:
        logger.warning(f"[models] couldn't check the model files' links: {e}")


def pref_path(prefs, key) -> str:
    """A Preferences path as the desktop resolves it (a folder inside Fizgig is stored relative)."""
    v = str(prefs.get(key) or "").strip()
    return v if not v or os.path.isabs(v) else os.path.normpath(os.path.join(BASE_DIR, v))


PRESETS_DIR = user_data.PRESETS_DIR


class _RefModPresets:
    gui_label = refmod.LABEL
    presets = tuple(refmod.REFMOD_BUILT_IN_PRESETS.items())


def _preset_family(key):
    """What the preset calls need of a model: its name (the folder) and built-in presets."""
    return _RefModPresets if key == refmod.KEY else get_family(key)


def write_all_captions(text, folder, ext, overwrite=False):
    """The desktop's Write captions: the typed line (an edit's instruction, a slider's shared description) as the
    caption of every photo in the training folder. {exists, total} first when some already have one."""
    if not text:
        raise ValueError('Type the line first, e.g. "Apply my concert grade."')
    if not os.path.isdir(folder):
        raise ValueError("Set the training folder on the Start tab first.")
    photos = sorted(f for f in os.listdir(folder)
                    if os.path.splitext(f)[1].lower() in _TRAINING_PICTURES
                    and not is_mask_file(f) and os.path.isfile(os.path.join(folder, f)))
    if not photos:
        raise ValueError(f"No photos in {folder}.")
    if not ext.startswith("."):
        ext = "." + ext
    existing = [f for f in photos if os.path.exists(os.path.join(folder, os.path.splitext(f)[0] + ext))]
    if existing and not overwrite:
        return {"exists": len(existing), "total": len(photos)}
    from fizgig.web import caption_review
    from fizgig.web.image_edit import write_atomic
    written = skipped = 0
    for f in photos:
        target = os.path.join(folder, os.path.splitext(f)[0] + ext)
        with caption_review._lock:
            if caption_review.is_caption_locked(target):
                skipped += 1
                continue
            write_atomic(target, text.encode("utf-8"))
            written += 1
    append_log(f"[captions] wrote \"{text}\" to {written} of {len(photos)} photos in {folder}; "
               f"{skipped} reviewed and locked\n")
    return {"ok": True, "written": written, "reviewed_skipped": skipped}


def user_presets(desc) -> list:
    """The presets saved for this model, in either app (presets/<model's name>/<name>.json), by name."""
    d = os.path.join(PRESETS_DIR, desc.gui_label)
    try:
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
    except OSError:
        return []


PROMPT_SETS_DIR = os.path.join(PRESETS_DIR, "sample_prompts")


def prompt_sets() -> list:
    """The Samples tab's saved prompt sets, shared by every model (presets/sample_prompts/<name>.txt, one prompt a
    line), by name (#267)."""
    try:
        return sorted((f[:-4] for f in os.listdir(PROMPT_SETS_DIR) if f.endswith(".txt")), key=str.lower)
    except OSError:
        return []


def prompt_set_path(name) -> str:
    name = str(name or "").strip()
    if not name or any(c in name for c in '<>:"/\\|?*') or name.startswith("."):
        raise ValueError('A set\'s name can\'t be empty or hold < > : " / \\ | ? *')
    return os.path.join(PROMPT_SETS_DIR, name + ".txt")


def _code_stamp():
    """The newest change to the web UI's server code (and the shared modules it runs): a page served after an update
    while this server still runs the old code is told to restart it."""
    newest = 0.0
    for d in (os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "families")):
        try:
            newest = max([newest] + [os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".py")])
        except OSError:
            pass
    return newest


_STARTED_CODE = _code_stamp()


def default_output_dir() -> str:
    """The LoRA output folder in Preferences (the desktop's Preferences > Output Directories > LoRA output, the same
    prefs.json key), else output_loras inside Fizgig: where a model's LoRAs go until a folder is picked for it."""
    return pref_path(load_prefs(), "lora_output_dir") or OUTPUT_DEFAULT


def _draft_values(values):
    """Editable forms never own a queued/history launch identity."""
    from fizgig.krea2.refined_int4_archive import PIN_KEY
    out = dict(values or {})
    out.pop(PIN_KEY, None)
    out.pop("__continue", None)
    return out


def _gate_experimental_rehearsal(family_key, values, prefs):
    """Disable rehearsal for new submissions, not already recorded or running recipes."""
    if family_key == "krea2" and prefs.get("experimental_high_res_rehearsal") != "1" and "STAGE_REINFORCE" in values:
        values = {**values, "STAGE_REINFORCE": "0"}
    return values


def _fresh_precision(family_key, values):
    """Use only on new launches or their editable drafts, never historical resumes."""
    from fizgig.krea2.refined_int4_archive import migrate_fresh_precision
    return (family_key == "krea2" and not str(values.get("RESUME_TRAINING") or "").strip()
            and migrate_fresh_precision(get_family(family_key), values))


def _form_model_inputs(desc, values, queue_id, prefs, *, run_context=False):
    """Resolve displayed model paths from exactly the identity Start would use."""
    from fizgig.krea2.refined_int4_archive import preserve_edit_pin, pinned_models
    values = _draft_values(values)
    queue_id = str(queue_id or "")
    queue_item = webqueue.get(queue_id) if queue_id else None
    if queue_id and queue_item is None:
        raise ValueError("This run has left the queue; reopen settings for the current run.")
    migrated = False
    if queue_item:
        previous = queue_item.get("values") or {}
        continuation = previous.get("__continue")
        rec = history.get(continuation) if continuation else None
        values = preserve_edit_pin(desc.key, values, previous, history_values=(rec or {}).get("values"))
        if continuation:
            values["__continue"] = continuation
    elif run_context and desc.key == "krea2":
        with _lock:
            mode = _run.get("state")
            current = (dict(_run.get("values") or {}) if _run.get("family") == "krea2"
                       and mode in ("starting", "running", "paused") else {})
        if current:
            values = preserve_edit_pin(desc.key, values, current)
            if mode == "paused":
                values["RESUME_TRAINING"] = True
    elif not run_context:
        migrated = _fresh_precision(desc.key, values)
    pinned = pinned_models(desc.key, values)
    return values, {k: pinned.get(k, pref_path(prefs, k)) for k in form.model_keys(desc)}, migrated


def load_state() -> dict:
    return _read_json(STATE_FILE)


def recaption_with(captioner=""):
    """The Captions tab's model, as the caption worker's config (for detail-crop captions). Auto-recaption itself
    always uses Qwen3-VL. None when no captioner can be resolved (Qwen3-VL picked and its file is not set)."""
    saved = load_state().get("captions") or {}
    model = str(saved.get("model") or "")
    from fizgig.dataset import tag_captions
    from fizgig import captioners as _cap
    tid = tag_captions.tagger_id(model)
    if tid:
        from fizgig.user_data import MODELS_DIR
        pick = lambda k: (saved.get(k) or {}).get(tid) if isinstance(saved.get(k), dict) else None
        return {"backend": "tagger", "tagger": tid, "models_dir": MODELS_DIR, "model": model,
                "tags": {"min_score": pick("tagMin"), "max_tags": saved.get("tagMax"), "style": saved.get("tagStyle"),
                         "ratings": saved.get("tagRatings"), "char_score": pick("tagChar")}}
    desc = _cap.get(model)
    if desc is None:
        desc = _cap.get("qwen3vl")
    if desc is None:
        return None
    if isinstance(desc.files, _cap.PrefFile) and not captioner:
        return None
    cfg = {**captions._worker_config(desc, captioner, False), "model": desc.label}
    if desc.kind == "tags":
        cfg["threshold"] = float(saved.get("threshold") or 0.35)
        cfg["leave_out"] = [t.strip() for t in str(saved.get("leaveOut") or "").split(",") if t.strip()]
        cfg["underscores"] = bool(saved.get("underscores"))
    task = str(saved.get("task") or "")
    if task:
        cfg["task"] = task
    return cfg


def save_state(changes: dict):
    if not changes:
        return
    with _lock:
        s = load_state()
        s.update(changes)
        _write_json(STATE_FILE, s)


# ---- runs -------------------------------------------------------------------------------------------------------
STUDIO_PRESETS = os.path.join(user_data.PRESETS_DIR, "repair_studio")


def _frank_plan(desc, prefs):
    """The H3 Video base and Turbo LoRA that make H3 Image's block graft meaningful.

    Upstream 9.8.3 Frankenstein requires the Video-side Turbo LoRA; mixing
    undistilled video blocks into H3 Image's six-step sampler otherwise produces
    unusable previews. The mode is only exposed for opt-in compatible families.
    """
    if not getattr(desc, "frankenstein_with", ()):
        raise ValueError("This model family has no supported live Frankenstein pairing.")
    key, name, lora_key, strength = desc.frankenstein_with[0]
    other = pref_path(prefs, key)
    lora = pref_path(prefs, lora_key) if lora_key else ""
    problems = []
    if not other or not os.path.isfile(other):
        problems.append(f"Frankenstein mode needs {name}'s base model in Preferences.")
    if lora_key and not (lora and os.path.isfile(lora)):
        problems.append(f"Frankenstein mode needs {name}'s Turbo LoRA in Preferences.")
    return {"path": other, "name": name, "lora": lora,
            "strength": float(strength)}, problems


def _studio_desc(key):
    d = get_family(key)
    if d is None or d not in studio.families():
        raise ValueError("Repair Studio doesn't offer that model here yet.")
    return d


def _studio_samples(desc):
    """The web UI's Samples settings for this model (a workbench that follows the Samples tab previews with them). A
    value the tab never saved is what the tab shows: the Turbo's own steps and CFG while it renders (its file set,
    strength above 0 - Qwen's: 8 steps, CFG 1), else the plain model's (as the Samples tab's Turbo follow does)."""
    v = (load_state().get("values") or {}).get(desc.key) or {}
    blank = lambda x: x is None or str(x).strip() == ""
    sp, spd = desc.preview_speed(), desc.preview_speed_defaults()
    turbo = v.get("FAMILY_TURBO_STRENGTH")
    if blank(turbo):
        turbo = spd[1] if spd else 0
    from fizgig.families.form import turbo_ticked_off
    if turbo_ticked_off(desc, v):                 # the Use the Turbo LoRA tick off (MOSS-Image)
        turbo = 0
    f = pref_path(load_prefs(), sp.pref_key) if sp is not None and sp.pref_key else ""
    try:
        live = bool(f and os.path.isfile(f) and float(turbo) > 0)
    except (TypeError, ValueError):
        live = False
    steps, cfg = v.get("SAMPLE_STEPS"), v.get("SAMPLE_CFG_SCALE")
    if blank(steps):
        steps = spd[0] if live else desc.preview_steps
    if blank(cfg):
        cfg = f"{sp.settings.cfg:g}" if live else f"{desc.preview_cfg:g}"
    neg = v.get("SAMPLE_NEGATIVE")
    if neg is None:                     # never saved: the Samples tab's own default, as its box shows it
        neg = desc.preview_negative or ""
    # the Samples tab's preview-checkpoint tick (MOSS-Image's Use the SFT model for samples): the workbench renders
    # where training previews do - on the checkpoint while it's ticked, on the training model when it isn't
    ck = v.get("SAMPLE_CHECKPOINT")
    if blank(ck):
        ck = desc.preview_checkpoint_on
    ck = ck if isinstance(ck, bool) else str(ck).strip().lower() in ("1", "true", "yes", "on")
    # the preview look LoRA the Samples tab puts on Base previews (its tick and file), and the workbench's render
    # choice while that tab is on the training model (description.workbench_render_choice)
    lk = desc.preview_look()
    look = ""
    if lk is not None and v.get("FAMILY_PREVIEW_LOOK"):
        look = launch.look_path(desc, {"models": {lk.pref_key: pref_path(load_prefs(), lk.pref_key)}})
    render = str(load_prefs().get(f"workbench_render_{desc.key}") or "checkpoint")
    return {"steps": str(steps), "cfg": str(cfg), "turbo": str(turbo), "negative": neg,
            "turbo_live": live, "turbo_name": sp.name if sp is not None else "", "checkpoint": ck,
            "look": look, "render": "samples" if render == "samples" else "checkpoint"}


def _notify_image_change(folder, name, action):
    """Send edited or removed picture to the active trainer's epoch queue."""
    from fizgig.web.image_loss import queue_image_for_folder
    with _lock:
        live = _run.get("proc") is not None and _run["proc"].poll() is None
        rid = _run.get("history_id")
    if not live or not rid:
        return False
    rec = history.get(rid)
    return queue_image_for_folder(folder, name, action, rec)


def _gpu_training():
    """A training run is using the GPU: Repair Studio waits for it."""
    with _lock:
        return _run["proc"] is not None and _run["proc"].poll() is None


STUDIO_SETUPS = os.path.join(STUDIO_PRESETS, "setups")      # the desktop's Save / Load Setup folder


def _setup_path(name):
    name = re.sub(r'[\\/:*?"<>|]+', "_", str(name or "").strip()).strip(". ")
    if not name:
        raise ValueError("Give the setup a name.")
    return os.path.join(STUDIO_SETUPS, name if name.lower().endswith(".json") else name + ".json")


def _setups():
    """The saved setups (either app's): [{name, family}], newest first."""
    out = []
    if os.path.isdir(STUDIO_SETUPS):
        for f in os.listdir(STUDIO_SETUPS):
            p = os.path.join(STUDIO_SETUPS, f)
            if not f.lower().endswith(".json"):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    d = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and d.get("fizgig_repair_setup"):
                out.append((os.path.getmtime(p), {"name": f[:-5], "family": d.get("family", "")}))
    return [x for _t, x in sorted(out, key=lambda t: -t[0])]


def _pods_post(what, b):
    from fizgig.web import pod_stop, pods
    if on_pod():
        raise ValueError("The Pods tab is for the Fizgig on your own computer.")
    p = load_prefs()
    if what == "add":
        rows = pods.add(p, str(b.get("text") or ""), str(b.get("name") or ""))
        key = pod_stop.api_key(p)
        if key and rows[0].get("id"):            # a pod this account's key doesn't list: another account's, kept
            try:
                rows[0]["ours"] = any(a.get("id") == rows[0]["id"] for a in pods.account(key))
            except ValueError:
                pass
        update_prefs({"app_pods": rows})
        return {"ok": True, "pod": rows[0], "state": pods.probe(rows[0]["url"])}
    if what == "forget":
        update_prefs({"app_pods": pods.forget(p, str(b.get("url") or ""))})
        return {"ok": True}
    if what == "opened":
        update_prefs({"app_pods": pods.touch(p, str(b.get("url") or ""), str(b.get("name") or ""),
                                             str(b.get("lan_id") or ""))})
        return {"ok": True}
    if what == "key":                        # checked against RunPod before it is kept
        key = str(b.get("key") or "").strip()
        if key:
            found = pods.account(key)
            update_prefs({"runpod_api_key": key})
            return {"ok": True, "found": len(found)}
        update_prefs({"runpod_api_key": ""})
        return {"ok": True, "found": 0}
    key = pod_stop.api_key(p)
    if what in ("start", "stop", "delete"):
        if not key:
            raise ValueError("Starting, stopping and deleting pods from here needs your RunPod API key (below).")
        pid = str(b.get("id") or "")
        if not pods.POD_ID.match(pid):
            raise ValueError("No such pod.")
        if what == "start":
            pods.start(key, pid, int(b.get("gpus") or 1))
        elif what == "delete":                # the Pods tab's Delete pod, after its own confirm in the row
            pods.terminate(key, pid)
        else:
            pods.stop(key, pid)
        return {"ok": True}
    raise ValueError("Unknown pods action.")


_STUDIO_DL_SETUP = []      # the setup Download tweaked writes into the picture (the page sends it first)


def _studio_post(what, b):
    """Repair Studio's actions (fizgig/web/studio.py runs them in its worker)."""

    # Experimental offline checkpoint mixing: separate CPU worker; never alters training or loaded Studio state.
    if what.startswith("checkpoint_mix/"):
        from fizgig.web import checkpoint_mixer
        action = what.split("/", 1)[1]
        if action == "inspect":
            return checkpoint_mixer.inspect(b)
        if action == "start":
            return checkpoint_mixer.start(b)
        if action == "cancel":
            return checkpoint_mixer.cancel()
        raise ValueError("Unknown checkpoint mixer action.")
    # Studio has one GPU worker. A stale browser tab must not update, cancel,
    # unload or save another tab's current model. Unscoped legacy/internal
    # requests remain compatible; new web tabs always supply a session.
    if what in ("keep", "map", "render", "cancel", "donor", "primary", "settings", "save",
                "frank_export", "reset"):
        studio.require_studio_session(b.get("studio_session"))
    if what == "download_setup":
        data = b.get("data") or {}
        if not isinstance(data, dict) or not data.get("fizgig_repair_setup"):
            raise ValueError("Not a setup.")
        _STUDIO_DL_SETUP[:] = [data]
        return {"ok": True}
    if what == "setup_save":                 # the whole session in one file, the desktop's format (Save Setup)
        data = b.get("data") or {}
        if not isinstance(data, dict) or not data.get("fizgig_repair_setup"):
            raise ValueError("Not a setup.")
        p = _setup_path(b.get("name"))
        if os.path.exists(p) and not b.get("overwrite"):
            return {"exists": True, "name": os.path.basename(p)[:-5]}
        os.makedirs(STUDIO_SETUPS, exist_ok=True)
        user_data.write_json(p, data)
        return {"ok": True, "name": os.path.basename(p)[:-5]}
    if what == "load":
        if _gpu_training():
            raise ValueError("A training run is using the GPU. Repair Studio can load when it finishes.")
        from fizgig.web import tools
        if tools.holding_gpu():
            raise ValueError("The Profiler is rendering on the GPU. Studio can load when it finishes (or Stop it).")
        desc = _studio_desc(b.get("family", ""))
        prefs = load_prefs()
        if desc.video_workbench:
            settings = None
            kw, status, problems = studio.plan_video(desc, prefs, pref_path, checkpoint=str(b.get("h3_model") or ""),
                                                     base=str(b.get("base") or ""))
        else:
            kw, settings, status, problems = studio.plan(desc, prefs, pref_path, fast=b.get("fast", True) is not False,
                                                         samples=_studio_samples(desc), negative=b.get("negative"))
        if b.get("frankenstein"):
            # Base-model mixing is opt-in, H3 Image only, and not a training mode.
            if not getattr(desc, "frankenstein_with", ()):
                raise ValueError("Frankenstein mode isn't supported for this model.")
            frank, extra_problems = _frank_plan(desc, prefs)
            problems = list(problems) + extra_problems
            kw = dict(kw, frankenstein=frank)
            b = dict(b, primary="", donor="")
        if problems:
            raise ValueError(" ".join(problems))
        captions.unload()                       # the caption model leaves the GPU too
        load_id = studio.load(desc, str(b.get("primary") or "").strip(), str(b.get("donor") or "").strip(), kw, settings,
                              status, b.get("turbo", True), canvas=b.get("canvas") if desc.video_workbench else None,
                              studio_session=b.get("studio_session") or "")
        return {"ok": True, "load_id": load_id}
    if what == "primary":
        if _gpu_training():
            raise ValueError("A training run is using the GPU.")
        from fizgig.web import tools
        if tools.holding_gpu():
            raise ValueError("The Profiler is using the GPU.")
        return {"ok": True, "load_id": studio.primary(str(b.get("path") or "").strip())}
    if what == "keep":
        return {"path": studio.keep_tweaked()}
    if what == "map":                        # maps over the Tweaked render (where the LoRA acts, the tweaks, the trigger)
        return studio.map_request(b.get("state") or {}, b.get("trigger") or "", bool(b.get("blocks")))
    if what == "render":
        extra = {k: b.get(k) for k in ("video", "audio", "keyframes", "ref_mode", "mix")
                 if b.get(k) is not None}
        setup = b.get("setup")
        if isinstance(setup, dict) and setup.get("fizgig_repair_setup"):
            extra["_setup"] = setup
        return studio.render(b.get("state") or {}, extra=extra)
    if what == "cancel":
        studio._send({"cmd": "cancel"})
        return {"ok": True}
    if what == "donor":
        studio.donor(str(b.get("path") or "").strip())
        return {"ok": True}
    if what == "settings":
        desc = _studio_desc(b.get("family", ""))
        ps = None
        if desc.workbench_follows_samples and "negative" in b:
            ps = studio.plan(desc, load_prefs(), pref_path, samples=_studio_samples(desc), negative=b.get("negative"))[1]
        ro = studio.studio_tokens(desc, load_prefs()) if b.get("options") else None    # Studio's own sampler pick
        studio.settings(turbo=b.get("turbo"), preview_settings=ps, render_options=ro)
        return {"ok": True}
    if what == "save":
        out = str(b.get("out") or "").strip()
        if not out.lower().endswith(".safetensors"):
            raise ValueError("Give the file a name ending in .safetensors.")
        if not os.path.isdir(os.path.dirname(os.path.abspath(out))):
            raise ValueError("That folder isn't there.")
        if os.path.exists(out) and not b.get("overwrite"):
            return {"exists": True}
        studio.save(out, b.get("state") or {}, b.get("include_donor"), compact_mix=b.get("compact_mix") is True)
        return {"ok": True}
    if what == "frank_export":
        # Export a new H3 Image base checkpoint, never over either source.
        out = os.path.abspath(str(b.get("out") or "").strip())
        if not out.lower().endswith(".safetensors"):
            raise ValueError("Name the blended model as a .safetensors file.")
        if not os.path.isdir(os.path.dirname(out)):
            raise ValueError("The output folder doesn't exist.")
        own = studio.status().get("frank_out") or ""
        if not studio.status().get("frankenstein"):
            raise ValueError("Load Frankenstein mode before exporting a blend.")
        if os.path.abspath(out) == os.path.abspath(own) and not b.get("overwrite"):
            return {"exists": True}
        if os.path.exists(out) and not b.get("overwrite"):
            return {"exists": True}
        studio.frank_export(out, b.get("state") or {})
        return {"ok": True}
    if what == "reset":
        studio.reset(studio_session=b.get("studio_session") or "")
        return {"ok": True}
    if what in ("preset_save", "preset_load"):
        key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(b.get("family") or ""))
        name = str(b.get("name") or "").strip()        # any name a file can have, as the desktop's
        if not name or name.startswith("✨") or any(c in name for c in '<>:"/\\|?*') or name in (".", ".."):
            raise ValueError('Give the preset a name (not < > : " / \\ | ? *).')
        path_ = os.path.join(STUDIO_PRESETS, key, name + ".json")
        if what == "preset_load":
            with open(path_, encoding="utf-8") as f:
                return {"blocks": (json.load(f) or {}).get("blocks") or {}}
        if os.path.exists(path_) and not b.get("overwrite"):
            return {"exists": True}
        os.makedirs(os.path.dirname(path_), exist_ok=True)
        with open(path_, "w", encoding="utf-8") as f:     # the desktop's format: {"blocks": {...}, "family": ...}
            json.dump({"blocks": b.get("blocks") or {}, "family": b.get("family")}, f, indent=2)
        return {"ok": True}
    raise ValueError("unknown action")


def _rm_metas(b):
    """RefMod Toolkit: the folder's mods (and the LoRA's, a ReFLoRA's) by their picker names."""
    from fizgig.web import refmod_studio as rms
    return {m["name"]: m for m in rms.scan(str(b.get("folder") or "").strip(), str(b.get("lora") or "").strip())["mods"]}


def _rm_family(b):
    from fizgig.web import refmod_studio as rms
    fams = {d.key: d for d in rms.families()}
    desc = fams.get(str(b.get("family") or "")) or next(iter(fams.values()), None)
    if desc is None:
        raise ValueError("No model offers RefMod Toolkit.")
    return desc


def _rm_plan(b):
    """(desc, load plan, audio VAE there) for the model and base the page picked."""
    desc = _rm_family(b)
    kw, _status, problems = studio.plan_video(desc, load_prefs(), pref_path, checkpoint=str(b.get("model") or ""),
                                              base=str(b.get("base") or ""), refmod=True)
    if problems:
        raise ValueError(" ".join(problems))
    return desc, kw, bool(kw.get("audio_vae_path"))


def _refmod_post(what, b):
    """RefMod Toolkit's actions (fizgig/web/refmod_studio.py; renders on the Studio worker)."""
    from fizgig.web import refmod_studio as rms
    st = b.get("state") or {}
    if what == "calc":                       # the tokens readout, reference map, ComfyUI readout, prompt hints
        metas = _rm_metas(st)
        desc = _rm_family(st)
        try:
            audio_ok = bool(_rm_plan(st)[2])
        except ValueError:
            audio_ok = False
        j = rms.job(st, metas, audio_ok, desc.video_controls)
        return {"tokens": rms.tokens(st.get("rows"), metas, st.get("retention")), "ref_map": j["ref_map"],
                "readout": j["readout"], "hints": rms.prompt_hints(st.get("rows"), metas), "describe": j["describe"]}
    if what in ("render", "sweep"):
        if _gpu_training():
            raise ValueError("A training run is using the GPU. RefMod Toolkit can render when it finishes.")
        from fizgig.web import tools
        if tools.holding_gpu():
            raise ValueError("The Profiler is rendering on the GPU - wait for it, or Stop it.")
        desc, kw, audio_ok = _rm_plan(st)
        metas = _rm_metas(st)
        vc = desc.video_controls
        if what == "render":
            j = rms.job(st, metas, audio_ok, vc)
            jobs, label = [j["job"]], j["describe"]
        else:
            kind = str(b.get("sweep") or rms.SWEEPS[0])
            js = [rms.job(st, metas, audio_ok, vc, dict(ov, frames=vc.sweep_frames, label=lbl))
                  for lbl, ov in rms.sweep_items(kind, st)]
            for x in js:
                x["job"]["sound"] = False
            j, jobs, label = js[0], [x["job"] for x in js], kind
        if not j["job"]["prompt"]:
            raise ValueError("Enter a prompt.")
        n_refs = sum(r["copies"] for r in j["job"]["rows"] if r["on"] and r["value"] > 0)
        canvas = [j["job"]["width"], j["job"]["height"], j["job"]["frames"], 0, n_refs]
        captions.unload()
        got = studio.refmod_render(desc, kw, canvas, what, jobs, j["lora"], j["compare"], j["base_key"], label=label)
        return dict(got, active=j["active"])
    if what == "cancel":
        return {"ok": studio.refmod_cancel()}
    if what == "lora":
        return rms.lora_info(str(b.get("path") or ""), str(b.get("folder") or ""))
    if what == "curve_save":
        return rms.curve_preset_save(b.get("name"), st.get("frame_curve"), st.get("step_curve"), st.get("step_on"),
                                     st.get("retention"), overwrite=bool(b.get("overwrite")))
    if what == "curve_load":
        return rms.curve_preset_load(b.get("name"))
    if what == "curve_delete":
        return rms.curve_preset_delete(b.get("name"))
    if what == "graph":
        return {"curve": rms.graph_preset(str(b.get("path") or ""))}
    if what == "setup_save":
        return rms.setup_save(b.get("name"), b.get("data") or {}, overwrite=bool(b.get("overwrite")))
    if what == "setup_load":
        return {"data": rms.setup_load(b.get("name"))}
    if what == "save_preview":
        it = studio.refmod_item(b.get("gen", 0), b.get("side") or "tweaked", b.get("i", 0))
        if it is None:
            raise ValueError("Nothing rendered yet.")
        return {"path": rms.save_item(it, str(b.get("out") or ""), "refmod_with_mods" if it["side"] == "tweaked"
                                      else "refmod_" + re.sub(r"[^A-Za-z0-9_-]+", "_", it.get("label") or it["side"]))}
    if what == "save_strip":
        return {"path": rms.save_strip(studio.refmod_chips(), str(b.get("out") or ""), studio.refmod_status()["sweep"])}
    if what == "bake":
        rows = st.get("rows") or []
        i = int(b.get("row", 0))
        if not 0 <= i < len(rows):
            raise ValueError("Pick the row to bake.")
        return rms.bake(rows[i], _rm_metas(st), st.get("retention"), st.get("frame_curve"), str(b.get("name") or ""))
    if what == "reflora":
        return rms.save_reflora(st.get("lora"), st.get("rows"), _rm_metas(st), st.get("retention"),
                                str(b.get("name") or ""))
    raise ValueError("unknown action")


def _files_family(key):
    """The family whose files a model runs on: RefMod runs on MiniMax H3's."""
    return get_family("minimax" if key == refmod.KEY else key)


def _refmod_plan(values, image_folder):
    """MiniMax H3 RefMod's launch (fizgig/families/refmod.py, the desktop's own): H3's files, the card's values."""
    prefs = load_prefs()
    h3 = get_family("minimax")
    values = dict(values or {})
    name = str(values.get("LORA_NAME") or "").strip() or "my_refmod"
    out_dir = str(values.get("LORA_OUTPUT_DIR") or "").strip() or default_output_dir()
    base = next((o for o in h3.options if o.key == "H3_TRAIN_BASE"), None)
    st = {**refmod.REFMOD_DEFAULTS, "MINIMAX_REFMOD_GRID": refmod.REFMOD_GRID_OPTIONS[0], "SEED": 42,
          "BLOCKS_SWAP": "auto", "DATASET_MEGAPIXELS": "0.25",
          **{k: v for k, v in values.items() if not str(k).startswith("__")},
          "LORA_NAME": name, "LORA_OUTPUT_DIR": out_dir,
          "DATASET_CONFIG": os.path.join(DATASET_DIR, f"{_safe(name)}_web.toml"),
          "MINIMAX_TRAIN_BASE": refmod.minimax_train_base(values.get("H3_TRAIN_BASE") or (base.default if base else ""))}
    models = {k: pref_path(prefs, k) for k in form.model_keys(h3)}
    p = refmod.plan(st, models, python=sys.executable, repo_dir=BASE_DIR, image_folder=str(image_folder or "").strip(),
                    cache_root=pref_path(prefs, "cache_dir"), cache_dir_for=launch.cache_dir_for,
                    caching=values.get("ENABLE_CACHE", True) is not False)
    return None, st, p


def _multi_person_notes(vals, image_folder, multi_person=True):
    """The Subjects card's line under each subject: its trigger word, or (other people keeping their faces) the word
    it trains as and what it was read as - the subject's own boxes override - or why it can't be made."""
    from fizgig.families import multi_person as mp
    ext = str(vals.get("DATASET_CAPTION_EXT") or ".txt").strip() or ".txt"
    rows = [(str(image_folder or "").strip(), "FAMILY_DOP_TRIGGER", "FAMILY_DOP_CLASS")]
    if vals.get("FAMILY_MULTICONCEPT"):
        rows += [(str(vals.get(d) or "").strip(), t, c)
                 for d, t, c in form.CONCEPT_ROWS[:form.concept_count(vals) - 1]]
    notes, classes = {}, []
    dop = bool(vals.get("FAMILY_DOP"))
    fused_rules = []
    found = {}                     # the correction boxes' greyed text: the trigger word and class Fizgig read
    for n, (folder, tkey, ckey) in enumerate(rows, start=1):
        if not folder:
            notes[f"_subject{n}_as"] = ("Pick the training folder on the Start tab to see it here." if n == 1 else
                                        f"Pick subject {n}'s folder above to see it here.")
            continue
        trig = str(vals.get(tkey) or "").strip() or subject_trigger(folder, ext)
        cls = str(vals.get(ckey) or "").strip()
        auto_trig = subject_trigger(folder, ext)
        if auto_trig:
            found[tkey] = auto_trig
            got, _w = mp.subject(folder, auto_trig, "", ext) if multi_person else (None, "")
            if got:              # Isolation reads it from the captions; DOP alone uses only what's typed (#365)
                found[ckey] = got["phrase"].split()[-1]
        cap = mp.sample_caption(folder, trig.split(",")[0].strip() if trig else "", ext)
        lines = [f"Trigger word: {trig}" if trig else "Trigger word: none found in this folder's captions",
                 f"One of its captions: {cap}" if cap else "One of its captions: none found - caption the folder first"]
        if not multi_person:
            if dop and cap and trig:
                pairs = list(zip([t.strip() for t in trig.split(",") if t.strip()],
                                 [mp.class_phrase(c) for c in cls.split(",")] * 8))
                kept = mp.dop_caption(cap, pairs)
                lines += [f"Trains on: {cap}", f"And keeps as the model made it: {kept}" if kept else
                          "And keeps as the model made it: nothing - this caption has no trigger word"]
            elif cap:
                lines.append(f"Trains on: {cap} (as written)")
            notes[f"_subject{n}_as"] = "\n".join(lines)
            continue
        manual = bool(vals.get("FAMILY_MP_MANUAL"))
        kind = mp.kind_key(vals.get("FAMILY_SUBJECT_KIND" + ("" if n == 1 else str(n))))
        s, why = mp.subject_as_written(trig, cls, kind) if manual else mp.subject(folder, trig, cls, ext, kind)
        if not s:
            notes[f"_subject{n}_as"] = "\n".join(lines + [f"Can't keep other people's faces with this folder: {why}"])
            continue
        if s["phrase"]:
            classes.append(s["phrase"])
        fused_rules += s["rules"]
        lines[0] = (f"Trains as: {s['fused']} - a style or look, its trigger word kept as written. Use {s['fused']} "
                    "in your prompts; without it, pictures stay as the model made them." if s["kind"] == "style" else
                    f"Trains as: {s['fused']} - used as your captions write it ({s['phrase']}). Use "
                    f"{s['fused']} in your prompts." if manual else
                    f"Trains as: {s['fused']} - Fizgig joins the trigger word to what the subject is "
                    f"(\"{s['trigger']}, {s['phrase']}\" becomes \"{s['fused']}\"), which keeps the subjects apart. "
                    f"Your caption files aren't changed. Use {s['fused']} in your prompts.")
        if manual and cap and not re.search(r"(?<!\w)" + re.escape(s["fused"]) + r"(?!\w)", cap, re.I):
            lines.append(f"Check your captions: this one never uses {s['fused']} - with Use my captions exactly as "
                         f"written on, write {s['fused']} into them (see How to caption for this).")
        if cap:
            fused = mp.fuse(cap, s["rules"])
            kept = mp.dop_caption(fused, [(s["fused"], s["phrase"])])
            who = mp.stranger_example() or "one of 32 example people, described"
            lines += [f"Trains on: {fused}",
                      f"And keeps as the model made it: {kept}" if kept else
                      "And keeps as the model made it: nothing - this caption has no trigger word"]
            lines.append(f"Plus {mp.PER_SUBJECT} side-by-side pictures of {s['fused']} next to a stranger, e.g.: {who} "
                         f"on the left, and {s['fused']} on the right, {mp.TAIL}" if s["kind"] == "person" else
                         f"No side-by-side pictures: {s['fused']} isn't a person"
                         + (" (Subject {} is: From its captions found {})".format(n, s["phrase"])
                            if kind == "auto" and s["phrase"] else "") + ".")
        notes[f"_subject{n}_as"] = "\n".join(lines)
    notes["__placeholders"] = found
    if multi_person and fused_rules:          # the previews' prompts, as they will be read
        prompts = [ln.strip() for ln in str(vals.get("SAMPLE_PROMPT") or "").splitlines() if ln.strip()]
        read = [mp.fuse(p, fused_rules) for p in prompts]
        if any(a != b for a, b in zip(prompts, read)):
            notes["SAMPLE_PROMPT"] = "Previews will use: " + " | ".join(read)
    same = sorted({c for c in classes if classes.count(c) > 1})
    if same:                 # two women measured: right at epoch 16 where a woman and a man were at 10
        plural = lambda w: {"woman": "women", "man": "men", "child": "children", "person": "people"}.get(w, w + "s")
        words = {2: "Two", 3: "Three", 4: "Four"}
        kinds_ = " and ".join(f"{words.get(classes.count(c), classes.count(c))} of your subjects are "
                              f"{plural(c.split()[-1])}" for c in same)      # "Two of your subjects are women"
        notes["MAX_TRAIN_EPOCHS"] = f"{kinds_}: subjects of the same kind can need about 1.6x the epochs."
    return notes


def _plan(family_key, values, image_folder, resume="", ft_continue=None, models=None):
    """models: {pref key: path} in place of Preferences' (a run moved here trains on the files it was checked on)."""
    if family_key == refmod.KEY:
        return _refmod_plan(values, image_folder)
    desc = get_family(family_key)
    if desc is None:
        raise ValueError(f"Unknown family: {family_key}")
    prefs = load_prefs()
    values = dict(values or {})
    if family_key == "krea2" and values.get("RESOLUTION_STAGING") and "RESOLUTION_STAGE_PLAN" in values:
        from fizgig.krea2.resolution_staging import first_stage_values
        values = first_stage_values(values)
    from fizgig.krea2.refined_int4_archive import pinned_models, PIN_KEY
    models = {**(models or {}), **pinned_models(family_key, values)}
    if resume:
        values["RESUME_TRAINING"] = resume
    trig = folder_trigger(image_folder)
    if trig:                                         # the folder's own trigger word (Captions tab)
        values["CAPTION_TRIGGER_WORD"] = trig.rstrip(",").strip()
    # DOP's word to remove when a folder's box is empty: that folder's own trigger word
    ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip() or ".txt"
    values["DOP_FOLDER_TRIGGER"] = subject_trigger(image_folder, ext) if image_folder else ""
    for i, (d, _t, _c) in enumerate(form.CONCEPT_ROWS, start=2):
        concept = str(values.get(d) or "").strip()
        values[f"DOP_FOLDER_TRIGGER{i}"] = subject_trigger(concept, ext) if concept else ""
    name = str(values.get("LORA_NAME") or "").strip() or "my_lora"
    out_dir = str(values.get("LORA_OUTPUT_DIR") or "").strip() or default_output_dir()
    values.update(LORA_OUTPUT_DIR=out_dir, DATASET_CONFIG=os.path.join(DATASET_DIR, f"{_safe(name)}_web.toml"))
    captioner = captioner_for(prefs)
    raw_ovr = prefs.get("caption_qwen_instructions")
    inputs = form.inputs(
        desc, values, models={**{k: pref_path(prefs, k) for k in form.model_keys(desc)}, **(models or {})},
        python=sys.executable,
        repo_dir=BASE_DIR, image_folder=str(image_folder or "").strip(),
        cache_root=pref_path(prefs, "cache_dir"), samples_dir=os.path.join(out_dir, "sample"),
        inference_int8=str(prefs.get("inference_int8", "")).strip() in ("1", "True", "true"),
        vram_reclaim={k: prefs.get(k, d) for k, d in launch.RECLAIM_PREF_DEFAULTS.items()},
        captioner=captioner if captioner and os.path.isfile(captioner) else "",
        caption_overrides=dict(raw_ovr) if isinstance(raw_ovr, dict) else {},
        recaption_with=recaption_with(captioner if captioner and os.path.isfile(captioner) else ""),
        caption_concept=str((load_state().get("captions") or {}).get("concept") or ""))
    # auto-recaption's trigger word per folder: a sub-folder's or another subject's own (the Captions tab's for it, else
    # the word its captions open with), never the training folder's
    trig = {launch.item_prefix(rel): subject_trigger(f, ext) for rel, f in launch.run_subfolders(desc, inputs)}
    if inputs.get("multiconcept"):
        trig.update({f"s{i}:": str(values.get(f"DOP_FOLDER_TRIGGER{i}") or "")
                     for i, f in enumerate(inputs.get("extra_folders") or [], start=2) if f})
    inputs["recaption_triggers"] = trig
    if family_key == "krea2":
        pin = values.get(PIN_KEY)
        inputs["refined_on_demand"] = (pin.get("allow_download") is True if pin is not None else
            not (resume or ft_continue or values.get("__continue") or values.get("RESUME_TRAINING")))
        inputs["legacy_krea2_auto_nf4"] = bool(pin is not None and not inputs["refined_on_demand"])
    # a helper set to train a share: both halves keep gradient checkpointing, so they train with the same options
    inputs["keep_checkpointing"] = any(h.get("share") for h in (prefs.get("helpers") or []))
    if ft_continue:          # a paused fine-tune: from its checkpoint, for the rotations left (the cache is built)
        inputs.update(FAMILY_FT_CONTINUE=ft_continue["continue"], FAMILY_FT_ROTATIONS=str(ft_continue["rotations"]),
                      resuming=True)
    if resume or ft_continue or str(values.get("RESUME_TRAINING") or "").strip():
        inputs["recache"] = _size_changed(name, out_dir, values)
    inputs["_resolution_on_demand"] = bool(family_key == "krea2" and values.get("RESOLUTION_STAGING")
                                          and "RESOLUTION_STAGE_PLAN" in values)
    return desc, inputs, launch.plan(desc, inputs)


_SIZE_KEYS = ("DATASET_MEGAPIXELS", "CLIP_MEGAPIXELS")
# the settings a Resume takes from the form as it is now: the Samples tab's, block swap (memory only, the results
# are the same), the save schedule (when checkpoints are written) and the learning rate (the run trains on at the
# new one, logged); the rest trains on as it was
_RESUME_SAMPLE_KEYS = ("SAMPLE_PROMPT", "SAMPLE_PAIRS", "SAMPLE_PAIRED", "SAMPLE_SEED", "SAMPLE_WIDTH", "SAMPLE_HEIGHT", "SAMPLE_STEPS",
                       "SAMPLE_CFG_SCALE", "FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_ON", "SAMPLE_CHECKPOINT",
                       "FAMILY_PREVIEW_LOOK",                                              # + the SFT look tick
                       "SAMPLE_EVERY_N_EPOCHS", "SAMPLE_LATER", "SAMPLE_UNTIL_EPOCH", "SAMPLE_EVERY_AFTER",
                       "BLOCKS_SWAP", "SAVE_EVERY_N_EPOCHS", "SAVE_LATER", "SAVE_UNTIL_EPOCH", "SAVE_EVERY_AFTER",
                       "LEARNING_RATE")


# a prompt slider's live prompts: the request the web UI writes, and what the trainer took (fizgig.families.train's
# SLIDER_LIVE / SLIDER_LIVE_APPLIED - named here so the server never imports torch)
SLIDER_LIVE, SLIDER_LIVE_APPLIED = ".slider_prompts.json", ".slider_prompts_applied.json"
_SLIDER_LIVE_KEYS = {"base": "FAMILY_SLIDER_BASE", "pos": "FAMILY_SLIDER_POS", "neg": "FAMILY_SLIDER_NEG",
                     "guidance": "FAMILY_SLIDER_GUIDANCE", "anchors": "FAMILY_SLIDER_ANCHORS"}


def _prompt_slider_run(run) -> bool:
    """The run going is a prompt slider (its prompts can change while it trains)."""
    v = run.get("values") or {}
    desc = get_family(run.get("family") or "")
    if desc is None or not getattr(desc, "slider_training", False) or form._kind(desc, v) != "slider":
        return False                                  # the run's values hold the Kind label, as the form does
    srcs = form.slider_sources(desc)
    return srcs == ["prompts"] or (len(srcs) > 1 and str(v.get("FAMILY_SLIDER_SOURCE") or "") == "Prompts")


def _slider_live_status(run):
    """{base, pos, neg, guidance, epoch (when the trainer last took new ones, else None), waiting} for the Training
    tab's Slider prompts panel, or None for any other run."""
    if not _prompt_slider_run(run):
        return None
    v, out = run.get("values") or {}, run.get("output_dir") or ""
    want = _read_json(os.path.join(out, SLIDER_LIVE)) if out else {}
    got = _read_json(os.path.join(out, SLIDER_LIVE_APPLIED)) if out else {}
    lines = lambda x: [s.strip() for s in (x.splitlines() if isinstance(x, str) else (x or [])) if str(s).strip()]
    same = lambda a, b: all(str(a.get(k) or "") == str(b.get(k) or "") for k in ("base", "pos", "neg")) and \
        lines(a.get("anchors")) == lines(b.get("anchors")) and         float(a.get("guidance") or 0) == float(b.get("guidance") or 0)
    return {**{k: str(v.get(key) or "") for k, key in _SLIDER_LIVE_KEYS.items()}, "epoch": got.get("epoch"),
            "waiting": bool(want) and not (got and same(want, got))}


def _size_changed(lora, out_dir, values):
    """A resume that trains at another size from now on (Target Megapixels, a clip family's clip size) caches again
    first; a run Fizgig has no record of does too, to be safe. Unchanged: the cache is used as it is."""
    from fizgig.web import history
    old = history.last_values(lora, out_dir)
    if old is None:
        return True

    def num(v):
        try:
            return round(float(str(v).strip()), 4)
        except ValueError:
            return str(v or "").strip()
    return any(num(old.get(k, "")) != num(values.get(k, "")) for k in _SIZE_KEYS)


def _rebuilding_cache(plan):
    """Whether a plan is making the cache it will train on: its settings aren't proven until that pass finishes."""
    return any(s.name.startswith(n) for s in plan.stages for n in ("Cache Preparation", "Text Encoder Caching"))


def _ref_strength(v):
    """Royale's reference strength: 0 to 2 (0 = the reference off), 1 when there is none - as the desktop's."""
    try:
        return max(0.0, min(2.0, float(str(v).strip())))
    except (TypeError, ValueError):
        return 1.0


def _seed(v, default):
    """A seed from the page: its number (0 is a seed too), the default when there is none."""
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:80] or "run"


def _metadata_revision(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@lru_cache(maxsize=4096)
def _read_safetensors_meta(path, signature) -> dict:
    """Cache only successfully parsed headers, keyed by file identity and revision."""
    # Windows path and descriptor stat fields can legitimately differ.
    # Compare each kind against its own snapshot, as archive verification does.
    if _metadata_revision(os.stat(path)) != signature:
        raise ValueError("Checkpoint changed before header read")
    with open(path, "rb") as f:
        opened = _metadata_revision(os.fstat(f.fileno()))
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < (64 << 20) or n > opened[2] - 8:
            raise ValueError("Invalid safetensors header length")
        raw = f.read(n)
        if len(raw) != n:
            raise ValueError("Incomplete safetensors header")
        header = json.loads(raw)
        if (_metadata_revision(os.fstat(f.fileno())) != opened
                or _metadata_revision(os.stat(path)) != signature):
            raise ValueError("Checkpoint changed during header read")
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    meta = header.get("__metadata__") or {}
    if not isinstance(meta, dict):
        raise ValueError("Invalid safetensors metadata")
    return meta


def _safetensors_meta(path, st=None) -> dict:
    """Shared, bounded header cache for output listings and checkpoint polling."""
    try:
        st = st if st is not None else os.stat(path)
        signature = _metadata_revision(st)
        return _read_safetensors_meta(os.fspath(path), signature)
    except (OSError, ValueError):
        return {}


def _fizgig_made(meta) -> bool:
    """Trained by Fizgig: its LoRAs name it as their network module, its fine-tunes carry fizgig_finetune."""
    return "fizgig" in str(meta.get("ss_network_module", "")).lower() or bool(meta.get("fizgig_finetune"))


def output_folders() -> list:
    """Every folder Fizgig saves LoRAs and fine-tunes to: the web UI's per-model output folders, the desktop app's
    (its .last_used.json lora_output_dirs), the default output_loras, and the runs going now."""
    found = [OUTPUT_DEFAULT, default_output_dir()]
    for vals in (load_state().get("values") or {}).values():
        if isinstance(vals, dict) and vals.get("LORA_OUTPUT_DIR"):
            found.append(vals["LORA_OUTPUT_DIR"])
    desk = _read_json(LAST_USED_FILE).get("lora_output_dirs")      # the old desktop app's per-model folders
    if isinstance(desk, dict):
        found += [v for v in desk.values() if isinstance(v, str) and v]
    with _lock:
        found.append(_run.get("output_dir") or "")
    found += __import__("fizgig.web.helpers", fromlist=["x"]).home_folders()     # pods' runs brought home
    out, seen = [], set()
    for f in found:
        f = pref_path({"x": f}, "x") if f else ""
        key = os.path.normcase(os.path.abspath(f)) if f else ""
        if f and key not in seen and os.path.isdir(f):
            seen.add(key)
            out.append(os.path.abspath(f))
    return out


# an epoch checkpoint, Save now (-step0001234), early stop (-best) or rolling best.
# Keep the longest suffixes before plain -best, so these stay grouped under the run.
_CKPT = re.compile(r"^(.*?)-(?:(\d{6})|step(\d{7,})|best(?:-train|-val)?|"
                   r"best-early-[0-9a-f]{32}-run[0-9a-f]{16}|"
                   r"best-(?:train|val)(?:-run[0-9a-f]{16})?-step\d{7,})$")


def list_outputs(fizgig_only=True) -> dict:
    """Runs, newest first: {name, folder, files (the final first, then its checkpoints newest first), time,
    samples (how many previews)}; `hidden` counts the other LoRAs left out when fizgig_only."""
    from concurrent.futures import ThreadPoolExecutor
    runs, hidden, now = {}, 0, time.time()
    folders = output_folders()
    for folder in folders:
        try:
            entries = [e for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(".safetensors")]
        except OSError:
            continue
        stats = []
        for e in entries:
            try:
                st = e.stat()
            except OSError:
                continue                         # a file disappeared during the scan
            if now - st.st_mtime >= 5:            # not one still being written
                stats.append((e, st))
        # Read independent headers in parallel on cold scans; reuse the stat
        # already obtained for age and size instead of querying the path again.
        with ThreadPoolExecutor(16) as pool:
            metas = list(pool.map(lambda pair: _safetensors_meta(pair[0].path, pair[1]), stats))
        previews = _folder_previews(folder)
        for (e, st), meta in zip(stats, metas):
            if fizgig_only and not _fizgig_made(meta):
                hidden += 1
                continue
            stem = e.name[:-len(".safetensors")]
            m = _CKPT.match(stem)
            base, epoch = (m.group(1), int(m.group(2)) if m.group(2) else None) if m else (stem, None)
            r = runs.setdefault((folder, base), {"name": base, "folder": folder, "files": [], "time": 0})
            r["files"].append({"name": e.name, "path": e.path, "size": st.st_size, "time": st.st_mtime,
                               "epoch": epoch, "kind": "finetune" if meta.get("fizgig_finetune") else "lora"})
            r["time"] = max(r["time"], st.st_mtime)
            r["samples"], r["samples_bytes"] = previews.get(base, (0, 0))
    for r in runs.values():
        r["files"].sort(key=lambda f: (f["epoch"] is not None, -(f["epoch"] or 0), -f["time"]))
    return {"runs": sorted(runs.values(), key=lambda r: -r["time"]), "hidden": hidden,
            "folders": folders}


def _folder_previews(folder) -> dict:
    """{run name: (how many previews, their bytes)} for an output folder's sample/, scanned once: a preview is named
    <run>_e<epoch>_…, so its run is everything before the last "_e<digits>_"."""
    out = {}
    try:
        for e in os.scandir(os.path.join(folder, "sample")):
            if e.is_file() and os.path.splitext(e.name)[1].lower() in MEDIA:
                m = re.match(r"^(.*)_e\d+_", e.name)
                if m:
                    n, b = out.get(m.group(1), (0, 0))
                    out[m.group(1)] = (n + 1, b + e.stat().st_size)
    except OSError:
        pass
    return out


def _run_samples(folder, name):
    """A run's preview files in <output>/sample (they start with the run's name)."""
    sdir = os.path.join(folder, "sample")
    try:
        return sorted(e.path for e in os.scandir(sdir) if e.is_file()
                      and os.path.splitext(e.name)[1].lower() in MEDIA
                      and (re.match(r"^(.*)_e\d+_", e.name) or [None, None])[1] == name)  # not a longer-named run's
    except OSError:
        return []


def _zip_file(prefix, files) -> str:
    """files [(path, name in the zip)] in one stored zip under user_data/zips (a day-old leftover cleared first)."""
    import tempfile
    import zipfile
    zdir = user_file("zips")
    os.makedirs(zdir, exist_ok=True)
    for old in os.scandir(zdir):
        try:
            if time.time() - old.stat().st_mtime > 86400:
                os.remove(old.path)
        except OSError:
            pass
    fd, out = tempfile.mkstemp(prefix=prefix, suffix=".zip", dir=zdir)
    os.close(fd)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for p, arc in files:
            z.write(p, arc)
    return out


def dataset_zip(folder, captions_only, ext) -> str:
    """A training folder in one zip, for taking it home from a pod: its pictures, clips and songs with their captions
    (and Fizgig's own notes on it - look scores, exclusions), or the captions alone. The folder's own files only:
    removed/ and excluded_by_look/ stay behind."""
    try:
        entries = [e for e in os.scandir(folder) if e.is_file()]
    except OSError:
        raise ValueError("That folder isn't there.")
    ext = ext.lower()
    keep = [e for e in entries if e.name.lower().endswith(ext) or (not captions_only and (
        os.path.splitext(e.name)[1].lower() in MEDIA or re.fullmatch(r"fizgig_\w+\.json", e.name)))]
    if not keep:
        raise ValueError(f"No {ext} captions in that folder." if captions_only else "That folder is empty.")
    files = [(e.path, e.name) for e in sorted(keep, key=lambda e: e.name)]
    from fizgig.dataset import detail_crops
    if detail_crops.is_on(folder):                # its detail crops, in their folders (an upload puts them back there)
        m = os.path.join(folder, detail_crops.MASTERS)    # and its detail_masters/ (Train on the crops only): their source
        if os.path.isdir(m):
            files += [(e.path, f"{detail_crops.MASTERS}/{e.name}") for e in sorted(os.scandir(m), key=lambda e: e.name)
                      if e.is_file() and (e.name.lower().endswith(ext) or (not captions_only and
                                                                           os.path.splitext(e.name)[1].lower() in MEDIA))]
        for _label, d in detail_crops.sizes(folder):
            sub = f"{detail_crops.DIR}/{os.path.basename(d)}/"
            files += [(e.path, sub + e.name) for e in sorted(os.scandir(d), key=lambda e: e.name) if e.is_file()
                      and (e.name.lower().endswith(ext) or (not captions_only and os.path.splitext(e.name)[1].lower()
                                                            in MEDIA))]
    return _zip_file("dataset_", files)


def samples_zip(folder, name) -> str:
    """The run's previews in one zip (stored, not compressed: pictures and songs don't shrink), for downloading."""
    import zipfile
    files = _run_samples(folder, name)
    if not files:
        raise ValueError("This run has no previews.")
    import tempfile
    zdir = user_file("zips")
    os.makedirs(zdir, exist_ok=True)
    for old in os.scandir(zdir):                  # one left by a download that never finished, a day on
        try:
            if time.time() - old.stat().st_mtime > 86400:
                os.remove(old.path)
        except OSError:
            pass
    fd, out = tempfile.mkstemp(prefix="previews_", suffix=".zip", dir=zdir)   # each download its own file
    os.close(fd)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, os.path.basename(p))
    return out


def _checkpoint_kind(path, st=None) -> str:
    """Classify a checkpoint using the shared cached header, never its tensors."""
    return "finetune" if _safetensors_meta(path, st).get("fizgig_finetune") else "lora"


def run_outputs(folder, name) -> dict:
    """Everything a run made in its output folder, for Delete run: its LoRAs / checkpoints (<name>.safetensors,
    <name>-NNNNNN.safetensors), its resumable states (<name>-NNNNNN-state, <name>-state) and its previews in sample/.
    Only names that are exactly this run's: a longer-named run in the same folder (name2) is never caught."""
    ckpts, states = [], []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        entries = []
    for e in entries:
        if e.is_file() and e.name.lower().endswith(".safetensors"):
            stem = e.name[:-len(".safetensors")]
            m = _CKPT.match(stem)
            if (m.group(1) if m else stem) == name:
                ckpts.append(e.path)
        elif e.is_dir() and re.fullmatch(re.escape(name) + r"(-\d{6})?-state", e.name):
            states.append(e.path)
    previews = _run_samples(folder, name)

    def size(p):
        if os.path.isdir(p):
            return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
        return os.path.getsize(p)
    total = 0
    for p in ckpts + states + previews:
        try:
            total += size(p)
        except OSError:
            pass
    return {"checkpoints": ckpts, "states": states, "previews": previews, "bytes": total}


def delete_run(run_id, confirm=False) -> dict:
    """Delete run: what it would delete (confirm False), or delete it - its checkpoints, states and previews, and its
    line in the run history. The training folder is never touched. Refused while that run is training."""
    import shutil
    rec = history.get(run_id)
    if rec is None:
        return {"error": "That run isn't in the list any more."}
    folder, name = str(rec.get("output_dir") or ""), str(rec.get("lora") or "")
    same = lambda d, n: (os.path.normcase(os.path.abspath(d or ".")) == os.path.normcase(os.path.abspath(folder or "."))
                         and (n or "").lower() == name.lower())
    with _lock:
        web_live = _run["proc"] is not None and _run["proc"].poll() is None or _run["state"] in ("starting", "running")
        if web_live and same(_run["output_dir"], _run["lora"]):
            return {"error": "That run is training now. Stop it first."}
    found = run_outputs(folder, name) if folder and name else {"checkpoints": [], "states": [], "previews": [],
                                                              "bytes": 0}
    if not confirm:
        return {"ok": True, "checkpoints": len(found["checkpoints"]), "states": len(found["states"]),
                "previews": len(found["previews"]), "bytes": found["bytes"], "folder": folder}
    failed = []
    for p in found["checkpoints"] + found["previews"]:
        try:
            os.remove(p)
        except OSError:
            failed.append(p)
    for p in found["states"]:
        try:
            shutil.rmtree(p)
        except OSError:
            failed.append(p)
    try:                                       # its loss graph's steps
        from fizgig.training import step_log
        os.remove(step_log.loss_path(folder, name))
    except OSError:
        pass
    for left in (f"likeness_{name}.json", f"style_{name}.json", f"gallery_{name}.owner"):   # its gallery scores
        try:
            os.remove(os.path.join(folder, "sample", left))
        except OSError:
            pass
    try:                                       # a pause record for this run would offer a Resume that can't work
        side = os.path.join(folder, ".fizgig_paused.json")
        with open(side, encoding="utf-8") as f:
            paused = json.load(f)
        if str(paused.get("output_name") or "") == name:
            os.remove(side)
    except (OSError, ValueError, AttributeError):
        pass
    if failed:
        return {"error": f"{len(failed)} file(s) couldn't be deleted (in use?), e.g. {failed[0]}. The run stays "
                         "in the list; try again."}
    history.remove(run_id)
    return {"ok": True}


def purge_runs(days, delete_data=False, include_paused=False, confirm=False, ids=None) -> dict:
    """Purge older than X days on Runs & outputs. With confirm False it only says which runs are past the cut-off,
    read off the history list alone: no folder is opened and nothing is sized, so a very long history previews
    instantly. With confirm True it takes them out. The cut-off counts from a run's end date, so a run still training
    - which has no end date at all - is never past it and is left alone; a paused run counts only when
    include_paused asks. delete_data off takes the runs off the list and touches nothing on disk; on, each one goes
    through delete_run exactly as the single Delete run does."""
    try:
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "Enter a number of days."}
    if not 1 <= days <= 365:
        return {"error": "Between 1 and 365 days."}
    cut = time.time() - days * 86400
    past, held = [], 0
    every = history.runs()
    for r in every:
        ended = r.get("ended_at")
        if not ended or float(ended) > cut:
            continue                        # no end date: still training, or a run nothing ever closed
        if not str(r.get("id") or ""):
            continue                        # no id: nothing to delete it by, so it isn't a purge candidate
        if str(r.get("result") or "") == "paused" and not include_paused:
            held += 1                       # past the cut-off, but a paused run only counts when asked
            continue
        past.append(r)
    if not confirm:
        listed = []
        for r in past:
            prog = r.get("progress") if isinstance(r.get("progress"), dict) else {}
            listed.append({"id": r.get("id"), "name": str(r.get("lora") or "run"),
                           "date": float(r.get("ended_at") or 0),
                           # how far the run got, off its own last figures: the epoch it reached and the number it was
                           # set to. Nothing is looked for on disk - a run that reported nothing simply shows no epoch.
                           "epoch": prog.get("epoch"), "total_epochs": prog.get("total_epochs")})
        return {"ok": True, "days": days, "count": len(past), "held": held, "runs": listed}
    if ids is not None:                     # only what the preview showed: a run that came past the cut-off since stays
        keep = {str(i) for i in ids}
        past = [r for r in past if str(r.get("id")) in keep]
    if not past:
        return {"error": f"Nothing ended more than {days} days ago."}
    # Files are found by output folder + LoRA name, so a run that shares both with a run staying on the list (two
    # starts under one name before names were made unique) would delete that run's files: those only leave the list
    going = {str(r.get("id")) for r in past}
    norm = lambda r: (os.path.normcase(os.path.abspath(str(r.get("output_dir") or "."))), str(r.get("lora") or "").lower())
    staying = {norm(r) for r in every if str(r.get("id")) not in going}
    purged, failed, shared = 0, [], 0
    for r in past:
        rid = str(r.get("id"))
        if delete_data and norm(r) in staying:
            history.remove(rid)
            purged += 1
            shared += 1
            continue
        if delete_data:
            out = delete_run(rid, confirm=True)
            if out.get("error"):            # this run's own files are stuck; the others still go
                failed.append(f"{r.get('lora') or 'run'}: {out['error']}")
                continue
        else:
            history.remove(rid)
        purged += 1
    return {"ok": True, "days": days, "purged": purged, "failed": failed, "shared": shared}


PAUSED_FILE = ".fizgig_paused.json"       # in the run's output folder, as the desktop writes it


def _record_pause(out_dir):
    """A run that paused: its continuation point (a fine-tune's checkpoint, else its newest complete state folder),
    written as the desktop's .fizgig_paused.json so the Resume survives a restart (of either app). False if there is
    nothing to resume from."""
    with _lock:
        fam, values, folder, name = _run["family"], dict(_run["values"]), _run["image_folder"], _run["lora"]
    desc = get_family(fam)
    ft = bool(desc is not None and desc.finetune and form._kind(desc, values) == "finetune")
    began = (history.get(_run.get("history_id")) or {}).get("started_at") or 0     # an earlier run's states don't count
    path = launch.latest_ft_checkpoint(out_dir, name) if ft else launch.latest_state(out_dir, name, began)
    if not path:
        return False
    side = {"mode": "ft" if ft else "state", "state_path": path, "output_name": name,
            "dataset_config": os.path.join(DATASET_DIR, f"{_safe(name)}_web.toml"),
            "network_dim": str(values.get("NETWORK_DIM", "")), "network_alpha": str(values.get("NETWORK_ALPHA", "")),
            "max_train_epochs": str(total_epochs(values)), "run": None,
            "web": {"family": fam, "values": values, "image_folder": folder}}
    try:
        _write_json(os.path.join(out_dir, PAUSED_FILE), side)
    except OSError:
        pass
    with _lock:
        _run.update(resume=path, resume_mode=side["mode"])
    return True


def _restore_pause():
    """At start-up: the last web run, if it paused (its record is still beside its saves), is paused again here."""
    lr = load_state().get("last_run") or {}
    values = lr.get("values") or {}
    name = str(values.get("LORA_NAME") or "").strip()
    out_dir = str(values.get("LORA_OUTPUT_DIR") or "").strip() or default_output_dir()
    try:
        with open(os.path.join(out_dir, PAUSED_FILE), encoding="utf-8") as f:
            side = json.load(f)
    except (OSError, ValueError):
        return
    if not isinstance(side, dict):
        return
    # A failed resume attempt may already have updated last_run. The marker
    # still describes the last accepted settings and the checkpoint they own.
    web = side.get("web")
    if isinstance(web, dict) and web.get("family") == lr.get("family"):
        lr = {**lr, **web}
        values = lr.get("values") or {}
    path, mode = str(side.get("state_path") or ""), str(side.get("mode") or "state")
    if mode != "ft" and path:
        from fizgig.training.state_safety import resolve_state
        path = resolve_state(path) or ""
    if (side.get("output_name") != name or not lr.get("family")
            or not (os.path.isfile(path) if mode == "ft" else os.path.isdir(path))):
        return
    from fizgig.web import helpers
    moved = helpers.move_restore(out_dir, name)     # it went on to train on another computer: no Resume here
    with _lock:
        _run.update(state="moved" if moved else "paused", family=lr["family"], values=values,
                    image_folder=lr.get("image_folder", ""), lora=name, output_dir=out_dir, resume=path,
                    resume_mode=mode)
    if moved:
        return
    webqueue.hold("The last run is paused. Resume it: the queue carries on after it finishes.", for_pause=True)


def _run_list_summary(rec):
    """History-only list: no checkpoint, model, log or dataset folder access."""
    keys = ("id", "source", "family", "lora", "output_dir", "image_folder",
            "started_at", "ended_at", "result", "progress", "curve", "notes")
    return {k: rec[k] for k in keys if k in rec}


def _run_list_details(runs, ids=None):
    """Inspect only requested runs; ownership still uses the whole history window."""
    from fizgig.web import image_loss
    from fizgig.training import step_log

    def folder(r):
        return os.path.normcase(os.path.abspath(r.get("output_dir") or "."))

    selected = [r for r in runs if ids is None or r.get("id") in ids]
    folders = {folder(r) for r in selected if r.get("output_dir")}
    owners = image_loss.owner_runs([r for r in runs if folder(r) in folders])
    newest = set()
    directory_entries = {}
    out = []
    for r in runs:
        key = (folder(r), (r.get("lora") or "").lower())
        owns = key not in newest
        newest.add(key)
        if ids is not None and r.get("id") not in ids:
            continue
        d = get_family(r.get("family") or "")
        details = {"id": r.get("id"),
                   "image_loss": bool(owners.get(r.get("id")) and d is not None and getattr(d, "loss_watch", False)),
                   "train_maps": owns and _maps_has(r.get("output_dir"), r.get("lora")),
                   "loss_graph": owns and os.path.isfile(step_log.graph_path(r.get("output_dir") or "", r.get("lora") or "")),
                   "continue": _continue_point(r, directory_entries=directory_entries) if owns else None}
        out.append({**r, **details} if ids is None else details)
    return out


def _continue_point(rec, *, directory_entries=None):
    """Where Continue on a run's card carries on from: {kind "state" | "ft", path, done, of, key, unit} - a LoRA's
    newest saved state (its epoch, of Max Train Epochs) or a fine-tune's newest checkpoint (its rotations, of Train
    for) - or None when there's nothing to continue from (no save left, a run training or moved away)."""
    if not rec or rec.get("source") != "web" or rec.get("result") in ("running", "moved"):
        return None
    desc = get_family(rec.get("family") or "")
    values, name, out = rec.get("values") or {}, rec.get("lora") or "", rec.get("output_dir") or ""
    if desc is None or not name or not out:
        return None
    # History may show many runs in one directory. Share only this request's
    # listing; actual Continue/Resume calls still discover and validate afresh.
    entries = {}
    if directory_entries is not None:
        key = os.path.normcase(os.path.abspath(out))
        if key not in directory_entries:
            try:
                directory_entries[key] = os.listdir(out)
            except OSError:
                directory_entries[key] = ()
        entries["entries"] = directory_entries[key]
    if desc.finetune and form._kind(desc, values) == "finetune":
        path = launch.latest_ft_checkpoint(out, name, **entries)
        if not path:
            return None
        left, done, _c = launch.ft_rotations_left(path, values.get("FAMILY_FT_ROTATIONS"),
                                                  values.get("FAMILY_FT_ROTATE_EVERY"))
        return {"kind": "ft", "path": path, "done": done, "of": done + left, "key": "FAMILY_FT_ROTATIONS",
                "unit": "rotation"}
    path = launch.latest_state(out, name, rec.get("started_at") or 0, **entries)  # not an earlier run's
    m = re.search(r"-(\d{6})-state$", path.removesuffix(".previous"))
    if not m:
        return None
    try:
        of = int(str(total_epochs(values) or "0").strip())
    except ValueError:
        of = 0
    done = state_epochs_done(path, int(m.group(1)))
    point = {"kind": "state", "path": path, "done": done, "of": of,
             "key": "MAX_TRAIN_EPOCHS", "unit": "epoch"}
    try:
        with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
            header = json.load(f)
        stages = (header.get("resolution_recipe") or {}).get("stages") or []
        if len(stages) > 1:
            from fizgig.krea2.resolution_staging import at_epoch
            point["done"] = int(header["epoch"])
            point["of"] = sum(s["epochs"] for s in stages)
            point["stages"] = len(stages)
            if point["done"] < point["of"]:
                index, spec = at_epoch(stages, point["done"])
                point.update(stage=index + 1, stages=len(stages),
                             stage_done=point["done"] - sum(s["epochs"] for s in stages[:index]),
                             stage_epochs=spec["epochs"])
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return point


def state_epochs_done(path, named):
    """The whole epochs a state folder holds: its name's number, except a Save & stop restore point's (named after
    the epoch it stopped inside: its training_state.json says the epochs done before it)."""
    try:
        with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta.get("mid_epoch"), dict):
            return int(meta["epoch"])
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return named


OOM_WAIT_S = 15                 # before an automatic retry: the failed process's memory is given back first


def _oom_recover(kind, stage_name, plan):
    """A run ran out of memory (oom.classify's kind): carry it on by itself when web/oom.py says so - a Continue from
    its newest save, or a fresh restart a step lighter - logged plainly and kept on its record. False when it
    stops here (the advice and what was tried are in the log); the caller then lets the queue move on."""
    rid = _run.get("history_id")
    rec = history.get(rid) or {}
    tries = [t for t in (rec.get("oom") or []) if isinstance(t, dict)]
    pt = _continue_point(rec)
    try:            # only a save this run made: an earlier run with the same name and folder leaves its own behind
        started = float(rec.get("started_at") or 0)        # the record's first start (a Continue keeps it)
        if pt and os.path.getmtime(pt["path"]) < started - 5:
            pt = None
    except (OSError, TypeError, ValueError):
        pass
    desc = get_family(rec.get("family") or "")
    values = {k: v for k, v in (rec.get("values") or {}).items() if not str(k).startswith("__")}
    prog = rec.get("progress") or _run.get("progress") or {}
    step = prog.get("step")
    try:
        per_epoch = int(prog.get("total_steps") or 0) // max(1, int(prog.get("total_epochs") or 1))
    except (TypeError, ValueError):
        per_epoch = 0
    finetune = bool(desc is not None and desc.finetune and form._kind(desc, values) == "finetune")
    done = f"{pt['unit']} {pt['done']}" if pt else ""

    def lighter():
        try:
            max_swap = int(desc.load_driver().max_blocks_to_swap() or 0)
        except Exception:
            max_swap = 0
        return oom.step_down(desc, values, plan, max_swap, launch.precision_key,
                             {**launch.PRECISION_LABELS, **getattr(desc, "precision_labels", {})})

    if stage_name != "Training" or desc is None or rec.get("source") != "web":
        d = {"do": "stop", "why": ""}            # a cache stage, or a run this server didn't start: advice only
    else:
        d = oom.decide(kind, tries, pt is not None, step, per_epoch, finetune, lighter)
    new_values, change = values, "same settings"
    if d["do"] != "stop" and d.get("lighter"):
        new_values, change = lighter()
        if new_values is None:
            d = {"do": "stop", "why": f"it can't go lighter ({change})"}
    if d["do"] == "stop":
        append_log(oom.summary(tries) + (f"Automatic recovery stopped: {d['why']}.\n" if tries and d["why"] else "")
                   + oom.advice(kind, pt is not None, done))
        return False
    tries.append({"kind": kind, "step": step, "at": time.time(),
                  "action": f"{'Continue from the newest save' if d['do'] == 'continue' else 'started again'} "
                            f"({change})"})
    history.set_field(rid, "oom", tries)
    append_log(f"\n↻ Out-of-memory recovery ({len(tries)} of {oom.MAX_TRIES}): {d['why']} - "
               f"{tries[-1]['action']}, in {OOM_WAIT_S} s.\n")
    t = threading.Timer(OOM_WAIT_S, _oom_go, args=(rid, d["do"], new_values, tries))
    t.daemon = True
    t.start()
    return True


def _oom_go(rid, do, values, tries):
    """The automatic Continue / restart _oom_recover scheduled; a run started meanwhile (Start, the queue) wins, and
    the queue then carries on."""
    rec = history.get(rid) or {}
    if do == "continue":
        r = _continue_run(rid, queue_ok=False, values=values)
    else:
        r = _start(rec.get("family") or "", values, rec.get("image_folder") or "")
        if isinstance(r, dict) and not r.get("error") and not r.get("problems") and _run.get("history_id"):
            history.set_field(_run["history_id"], "oom", tries)       # the new record carries the count on
    if not isinstance(r, dict) or r.get("error") or r.get("problems"):
        why = (r or {}).get("error") or "; ".join((r or {}).get("problems") or []) if isinstance(r, dict) else str(r)
        append_log(f"\nOut-of-memory recovery couldn't start the run again: {why}\n")
        push_notifications.emit("oom", rec.get("lora"))
        webqueue.on_run_ended("failed", rec.get("lora"), _queue_starter)


def _run_form(rec, values=None):
    """A run's model, training folder and settings as the Training tab loads them (Start again; a Continue that
    started, with the settings it carries on with, so the tab shows the run training and not the one before)."""
    if rec and rec.get("family") in (refmod.KEY, refmod.LABEL):
        return {"family": refmod.KEY, "values": {k: v for k, v in (values or rec.get("values") or {}).items()
                                                 if not str(k).startswith("__")},
                "image_folder": rec.get("image_folder") or ""}
    desc = get_family(rec.get("family", "")) if rec else None
    if desc is None:
        return {"error": "That run's model isn't available here."}
    vals = values or rec.get("values") or {}
    if rec.get("source") == "desktop":       # the desktop's settings, as a preset applies them, with the
        mk = {o.key for o in desc.options if o.tab == "model"}   # Base Model card's options beside them
        vals = {**form.apply_preset(desc, {}, vals, whole=True), **{k: v for k, v in vals.items() if k in mk}}
    return {"family": desc.key, "values": _draft_values(vals), "image_folder": rec.get("image_folder") or ""}


def _continue_run(run_id, more="", queue_ok=True, values=None):
    """Continue on Runs & outputs: the run trains on from its newest save, with its own settings and into its own
    record. more: the epochs (a fine-tune: rotations) to train to, for a run that already trained all it was set to.
    values: the settings to carry on with in place of the run's (a queued Continue edited on the queue). A run
    training here now: it goes on the queue instead, and continues when its turn comes."""
    rec = history.get(run_id)
    pt = _continue_point(rec)
    if pt is None:
        return {"error": "Nothing to continue from: this run's saved state isn't there any more."}
    explicit_override = values is not None
    values = {k: v for k, v in (values or rec.get("values") or {}).items() if not str(k).startswith("__")}
    if pt.get("stages") and rec.get("family") == "krea2":
        from fizgig.krea2.resolution_staging import recover_stage_values
        try:
            with open(os.path.join(pt["path"], "training_state.json"), encoding="utf-8") as f:
                values = recover_stage_values(values, json.load(f), explicit_override=explicit_override)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return {"error": str(exc)}
    from fizgig.krea2.refined_int4_archive import PIN_KEY
    saved_pin = (rec.get("values") or {}).get(PIN_KEY)
    if saved_pin is not None:
        values[PIN_KEY] = saved_pin
    if str(more or "").strip():
        try:
            target = int(str(more).strip())
            if values.get("RESOLUTION_STAGING") and pt["kind"] == "state":
                stages = resolution_schedule(values)
                remaining = target - sum(s["epochs"] for s in stages[:-1])
                if "RESOLUTION_STAGE_PLAN" in values:
                    values["RESOLUTION_STAGE_PLAN"] = [dict(s) for s in values["RESOLUTION_STAGE_PLAN"]]
                    values["RESOLUTION_STAGE_PLAN"][-1]["epochs"] = remaining
                else:
                    values[f"STAGE{len(stages)}_EPOCHS"] = str(remaining)
            else:
                values[pt["key"]] = str(target)
        except ValueError:
            return {"error": f"Train to: a whole number of {pt['unit']}s, please."}
    unit = pt["unit"] + "s"
    if pt["kind"] == "ft":
        left, done, cont = launch.ft_rotations_left(pt["path"], values.get("FAMILY_FT_ROTATIONS"),
                                                    values.get("FAMILY_FT_ROTATE_EVERY"))
        target = done + left
    else:
        done, target = pt["done"], int(str(total_epochs(values) or "0").strip() or 0)
    if done >= target:
        return {"need": pt["key"], "done": done, "unit": pt["unit"],
                "error": f"This run has trained all {target} {unit}. Choose how many {unit} to train to, then "
                         f"Continue."}
    with _lock:
        busy = _run["proc"] is not None and _run["proc"].poll() is None or _run["state"] in ("starting", "running")
    if busy:
        if not queue_ok:
            return {"error": "A run is already going. Stop or pause it first."}
        webqueue.add(rec["family"], {**values, "__continue": run_id, "__more": str(more or "")},
                     rec.get("image_folder") or "", rec.get("lora") or "", rec.get("output_dir") or "")
        return {"ok": True, "queued": True}
    note = f"=== Continuing {rec.get('lora')} from {os.path.basename(pt['path'])}: to {target} {unit} ==="
    if pt["kind"] == "ft":
        r = _resumed(_start(rec["family"], values, rec.get("image_folder") or "", ft_continue={
            "continue": cont, "rotations": left}, note=note, carry=run_id))
    else:
        r = _resumed(_start(rec["family"], values, rec.get("image_folder") or "", resume=pt["path"], note=note,
                            carry=run_id))
    if isinstance(r, dict) and not r.get("error") and not r.get("problems"):
        f = _run_form(rec, values)            # the Training tab then shows this run's settings (it kept the last ones)
        if not f.get("error"):
            r = {**r, "form": f}
    return r


# The run Fizgig was training when it was closed (or stopped, or crashed), offered again at the next start: carry it
# on, start the next queued run, or clear the queue. STATE_FILE's "interrupted" holds its history id until a choice is
# made or any run starts
_startup = {"offer": None}


def _startup_offer():
    """What the page asks at start-up, or None: {id, lora, can_continue, done, of, unit, queued}."""
    rid = str(load_state().get("interrupted") or "")
    rec = history.get(rid) if rid else None
    # a run that came here by a move belongs to the computer it came from, which follows it and brings it home
    if rec is None or rec.get("result") != "stopped" or (rec.get("values") or {}).get("__moved_in"):
        if rid:
            save_state({"interrupted": ""})
        return None
    pt = _continue_point(rec)
    queued = len(webqueue.status()["items"])
    can = bool(pt and (not pt["of"] or pt["done"] < pt["of"]))
    staged = bool((rec.get("values") or {}).get("RESOLUTION_STAGING"))
    if not can and not queued and not (staged and pt is None):
        save_state({"interrupted": ""})
        return None
    return {"id": rid, "lora": str(rec.get("lora") or ""), "can_continue": can, "done": pt["done"] if pt else 0,
            "of": pt["of"] if pt else 0, "unit": pt["unit"] if pt else "epoch", "queued": queued,
            **({k: pt[k] for k in ("stage", "stages", "stage_done", "stage_epochs") if k in pt} if pt else {})}


def _startup_done():
    _startup["offer"] = None
    save_state({"interrupted": ""})


def startup_choice(choice) -> dict:
    """The start-up question answered: "continue" (the interrupted run, from its last save; the queue follows it),
    "queue" (the next queued run starts; the interrupted one stays on Runs & outputs) or "fresh" (the queue emptied)."""
    offer = _startup["offer"]
    if not offer:
        return {"error": "Nothing is waiting to be decided."}
    if choice == "continue":
        if not offer.get("can_continue"):
            return {"error": "That run has no saved state to carry on from."}
        webqueue.unhold()
        r = _continue_run(offer["id"], queue_ok=False)
        if not isinstance(r, dict) or r.get("error") or r.get("problems"):
            webqueue.hold("The run before couldn't be carried on. Press Start queue to carry on with the next.")
            return r if isinstance(r, dict) else {"error": "It couldn't be carried on."}
        _startup_done()
        return {"ok": True, **{k: v for k, v in r.items() if k == "form"}}
    if choice == "queue":
        _startup_done()
        webqueue.release(_queue_starter)
        return {"ok": True}
    if choice == "fresh":
        for i in list(webqueue.status()["items"]):
            webqueue.remove(i["id"])
        _startup_done()
        return {"ok": True}
    return {"error": "Not a choice."}


def name_taken(values, inputs) -> str:
    """Why a new run can't take this name ("" = it can): a run of that name already has files in the same output
    folder - its LoRAs, saved states or previews. Two runs sharing a name share those files, so one would write over
    the other and Delete run on either would take both's. A run carrying that same run on is not a new one: the
    Resume Training box, Continue, a fine-tune's continuation. A run that made nothing (it failed before its first
    save) leaves the name free."""
    values = values or {}
    if str(values.get("RESUME_TRAINING") or "").strip() or values.get("__continue") or values.get("FAMILY_FT_CONTINUE"):
        return ""
    out, name = str(inputs.get("LORA_OUTPUT_DIR") or ""), str(inputs.get("LORA_NAME") or "")
    if not out or not name:
        return ""
    found = run_outputs(out, name)
    if not (found["checkpoints"] or found["states"] or found["previews"]):
        return ""
    return (f"A run named {name} already has files in {out}. Give this one another LoRA name ({next_run_name(name, out)} "
            f"is free), or delete that run on Runs & outputs first. To train that run further, use Continue on Runs & "
            f"outputs.")


def next_run_name(name, out_dir=""):
    """A name for another run of the same thing: name_2, then _3 and on, past every name in use - the run training,
    the queued runs, the runs in the history, and anything of that name in the output folder (a LoRA, its epochs, its
    saved states, a folder)."""
    name = str(name or "").strip() or "my_lora"
    used = {str(r.get("lora") or "").lower() for r in history.runs()}
    used |= {str(i.get("lora") or "").lower() for i in webqueue.status()["items"]}
    with _lock:
        used.add(str(_run.get("lora") or "").lower())
    out = str(out_dir or "").strip() or default_output_dir()
    try:
        there = [e.lower() for e in os.listdir(out)]
    except OSError:
        there = []

    def taken(n):
        low = n.lower()
        return low in used or any(e == low or e.startswith(low + ".") or e.startswith(low + "-") for e in there)
    for _ in range(10000):
        m = re.fullmatch(r"(.*)_(\d+)", name)
        name = f"{m.group(1)}_{int(m.group(2)) + 1}" if m else f"{name}_2"
        if not taken(name):
            break
    return name


LOG_CLEAR = "\x00clear\n"      # in the log where a run starts: the page's console begins again from there


def _folder_problem(e, out_dir) -> str:
    """Why a run's folder couldn't be made, and where to change it: a drive that isn't reachable is the usual one (a
    network drive disconnected, an external drive unplugged, or a path from another computer)."""
    where = getattr(e, "filename", None) or out_dir
    drive = os.path.splitdrive(str(where))[0]
    if drive and not os.path.exists(drive + os.sep):
        where = out_dir                         # the folder asked for, not just the missing drive's root
        why = (f"drive {drive} isn't reachable from here (a network drive that's disconnected, an external drive that "
               "isn't plugged in, or a path from another computer)")
    else:
        why = e.strerror or str(e)
    return (f"Couldn't make the run's folder {where}: {why}. Choose another LoRA output folder on the Training tab "
            f"(Output), or set the default in Preferences > LoRA output.")


def _resumed(result):
    """A resume that started: the queue held for that paused run stops showing as held."""
    if isinstance(result, dict) and not result.get("error") and not result.get("problems"):
        with _lock:
            already_rejected = _run.get("state") == "paused" and _run.get("pending_pause_marker")
        if not already_rejected:
            webqueue.resumed()
    return result


_claim = threading.Lock()                   # one Start at a time: checking and planning a run takes a few seconds


def _start(family_key, values, image_folder, resume="", ft_continue=None, note="", models=None, carry=""):
    # a second Start while the first is still being checked (a double click, two tabs, the queue) waits here and then
    # finds the first one going - before, each passed the check and three copies of one run trained at once
    with _claim:
        return _start_one(family_key, values, image_folder, resume, ft_continue, note, models, carry)


def _start_one(family_key, values, image_folder, resume, ft_continue, note, models, carry, *, pilot=None):
    if prep_jobs.busy() and prep_jobs.status().get("kind") == "training_crops":
        return {"error": "Training crop preparation is running. Finish it before starting training."}
    with _lock:
        if (_run["proc"] is not None and _run["proc"].poll() is None
                or _run["state"] in ("starting", "running") or _stop_pending(_run)):
            return {"error": "A run is already going or stopping. Stop or pause it first."}
    if studio.holding_gpu():                    # Repair Studio's model leaves the GPU for the run
        append_log("Unloading Repair Studio's model to free the GPU for this run.\n")
        studio.stop_worker()
    if captions.status()["state"] in ("loading", "running", "translating"):
        return {"error": "Captions are being made (Captions tab). Stop that first, then start the run."}
    from fizgig.web import tools
    if tools.holding_gpu():                     # a profile part-way: refused like captions, not thrown away
        return {"error": "The Profiler is rendering on the GPU. Wait for it, or Stop it, then start the run."}
    captions.unload()                                     # the run gets the GPU memory the caption model held
    from fizgig.web import helpers
    helpers.share_stop_all()       # this computer's own run comes first: a share it trains for another stops there
    if pilot:
        from fizgig.web.patch_queue import launch_plan
        desc, inputs, plan = launch_plan(pilot, BASE_DIR)
    else:
        if family_key == "krea2" and values.get("RESOLUTION_STAGING") and "RESOLUTION_STAGE_PLAN" in values:
            from fizgig.krea2.resolution_staging import first_stage_values
            values = first_stage_values(values)
        desc, inputs, plan = _plan(family_key, values, image_folder, resume, ft_continue, models)
    if plan.problems:
        return {"problems": plan.problems}
    from fizgig.krea2.refined_int4_archive import pin_launch
    if family_key == "krea2" and not pilot:
        values = pin_launch(values, inputs.get("models") or {}, allow_download=bool(inputs.get("refined_on_demand")))
    lk = desc.preview_look() if desc is not None else None
    if lk is not None and lk.fetch_on_use and (values or {}).get("FAMILY_PREVIEW_LOOK"):
        # a run started with the SFT look ticked (from the queue, a script or a helper's lead) fetches it as the
        # Samples tab's tick does: the run picks it up at a preview once it's there
        _look_fetch(desc, values, launch.look_path(desc, {"models": {lk.pref_key: pref_path(load_prefs(), lk.pref_key)}}))
    out_dir = inputs["LORA_OUTPUT_DIR"]
    # Keep a genuine pause restore point until resumed training accepts it.
    marker_path = os.path.join(out_dir, PAUSED_FILE)
    resuming = bool(resume or ft_continue or inputs.get("RESUME_TRAINING"))
    pause_marker = _read_json(marker_path) if resuming else None
    if not isinstance(pause_marker, dict) or pause_marker.get("output_name") != inputs["LORA_NAME"]:
        pause_marker = None
    for stale in (".pause_requested", ".sample_override.json", ".sample_now", ".save_now", ".reclaim_now",
                  ".savestop_now", ".savestop_failed", ".resolution_stage_request.json"):
        try:
            os.remove(os.path.join(out_dir, stale))
        except OSError:
            pass
    try:
        for d in plan.dirs:
            os.makedirs(d, exist_ok=True)
        for path, text in plan.files:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
    except OSError as e:
        return {"error": _folder_problem(e, out_dir)}
    helpers.share_cache_plan(                # a training share can make the cache on the helper the same way
        out_dir, inputs["LORA_NAME"], [s.cmd for s in plan.stages])
    for f in (SLIDER_LIVE, SLIDER_LIVE_APPLIED):     # an earlier run's live slider prompts are not this one's (a resume
        try:                                         # has the latest in its own values); cleared before it launches, so
            os.remove(os.path.join(out_dir, f))      # an Apply while it loads waits for its first epoch, not deleted
        except OSError:
            pass
    # a resume that is rebuilding its cache hasn't trained at these settings yet: the record keeps what the last
    # completed pass proved, and takes the new ones when the Training stage starts (in _run_stages)
    recaching = resuming and _rebuilding_cache(plan)
    with _lock:
        _run.update(state="starting", stage="", progressive_step=None, stage_edit=None, stage_timings=[], patch_pilot=bool(pilot), lora=inputs["LORA_NAME"], output_dir=out_dir, family=family_key,
                    values=dict(values), image_folder=image_folder, pause=False, save_stop=False, save_stop_note="", early_stop="",
                    resume="", resume_mode="", recaching=recaching, pending_pause_marker=pause_marker,
                    training_accepted=False, first_stage_pending=True, stop_before_spawn=False,
                    fresh_attempt=not resuming and not pilot, completed_training_steps=0, retry_setup=False)
    if not pilot:
        save_state({"last_run": {"family": family_key, "values": values, "image_folder": image_folder}})
    if _startup["offer"] or load_state().get("interrupted"):
        _startup_done()                              # a run is starting: the start-up question is answered
    hid = history.start("web", family_key, inputs["LORA_NAME"], out_dir, image_folder,
                        None if recaching else dict(values), resume=resuming, carry=carry)
    with _lock:
        _run["history_id"] = hid
    append_log(LOG_CLEAR)                    # this run's log on a clean console
    _open_run_log(inputs["LORA_NAME"])
    if note:
        append_log(note + "\n")
    for line in plan.console:
        append_log(line + "\n")
    runner_kwargs = {"handoff_models": dict(inputs.get("models") or {})} if inputs.get("_resolution_on_demand") else {}
    threading.Thread(target=_run_stages, args=(plan.stages, out_dir), kwargs=runner_kwargs, daemon=True).start()
    return {"ok": True, "stages": [s.name for s in plan.stages]}


def _start_patch_queue(body):
    from fizgig.web import patch_queue
    if body.get("family") != "krea2":
        raise ValueError("The FaPS comparison uses Krea 2.")
    folder = str(body.get("image_folder") or "").strip()
    values = body.get("values") or {}
    prefs = load_prefs()
    with _lock:
        if (_run["state"] in ("starting", "running", "paused") or _stop_pending(_run)
                or (_run["proc"] is not None and _run["proc"].poll() is None)):
            raise ValueError("Finish or stop the current run before starting the FaPS comparison.")
    output = str(values.get("LORA_OUTPUT_DIR") or "").strip() or default_output_dir()
    if body.get("retention"):
        jobs = patch_queue.retention_batch(folder, output)
    elif "progressive" in body or body.get("reinforcement"):
        paths = {k: pref_path(prefs, k) for k in ("krea2_raw_dit", "krea2_vae", "krea2_text_encoder")}
        # Validate both requests before persisting the queue or starting the control.
        jobs = []
        if body.get("reinforcement"):
            jobs.extend(patch_queue.reinforcement_batch(folder, output, paths, values))
        if "progressive" in body:
            custom = patch_queue.progressive_batch(folder, output, paths, values, body["progressive"])
            if jobs:
                jobs[0]["pilot"]["config"]["defer_review_zip"] = True
                custom[0]["pilot"]["config"]["reinforcement_run"] = os.path.basename(jobs[0]["pilot"]["root"])
            jobs.extend(custom)
    elif body.get("combined"):
        jobs = patch_queue.staged_batch(folder, output, combined=True)
    elif body.get("swap_benchmark"):
        jobs = patch_queue.swap_batch(folder, output)
    elif body.get("staged"):
        jobs = patch_queue.staged_batch(folder, output)
    elif body.get("ratios"):
        jobs = patch_queue.ratio_batch(folder, output)
    elif body.get("review"):
        jobs = patch_queue.comparison(folder, output)
    else:
        paths = {k: pref_path(prefs, k) for k in ("krea2_raw_dit", "krea2_vae", "krea2_text_encoder")}
        ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip()
        trigger = (folder_trigger(folder) or str(values.get("CAPTION_TRIGGER_WORD") or "")
                   or subject_trigger(folder, ext)).strip().rstrip(",")
        jobs = patch_queue.batch(folder, output, paths, values, trigger)
    webqueue.start_pilot(jobs, _queue_starter)
    status = webqueue.status()
    if status["held"]:
        return {"problems": [status["reason"]]}
    return {"ok": True, "output": jobs[0]["pilot"]["root"]}


def _queue_starter(item):
    """For webqueue.start_next: (True, "") once the item's run has started; (False, "wait: ...") while the GPU is
    busy elsewhere (this run, a caption job); (False, why) when it can't start."""
    with _lock:
        if (_run["proc"] is not None and _run["proc"].poll() is None
                or _run["state"] in ("starting", "running") or _stop_pending(_run)):
            return False, "wait: a run is training or stopping here"
    if captions.status()["state"] in ("loading", "running", "translating"):
        return False, "wait: captions are being made - the next run starts when they finish"
    try:
        cid = (item.get("values") or {}).get("__continue")
        if item.get("pilot"):
            with _claim:
                r = _start_one("krea2", item["values"], item["image_folder"], "", None, "", None, "", pilot=item)
        else:
            r = (_continue_run(cid, item["values"].get("__more") or "", queue_ok=False, values=item["values"]) if cid else
                 _start(item["family"], item["values"], item.get("image_folder") or ""))
    except Exception as e:
        return False, str(e)
    if r.get("ok"):
        return True, ""
    if r.get("error") and "Captions are" in r["error"]:
        return False, "wait: " + r["error"]
    return False, r.get("error") or "; ".join(r.get("problems") or ["it couldn't start"])


def _popen(cmd, *, run_id=None):
    """As the desktop's run_subprocess: UTF-8, unbuffered, the chosen GPU, its own process group (and below-normal
    priority on Windows, so the desktop stays smooth)."""
    env = gpu_env(dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
    if run_id is not None:
        env["FIZGIG_RUN_ID"] = str(run_id)
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                               | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            encoding="utf-8", errors="replace", env=env, cwd=BASE_DIR, **kw)


def pod_storage():
    """The pod volume's free space, as the desktop's RunPod card says it: (text, warn)."""
    try:
        u = shutil.disk_usage("/workspace")
    except OSError:
        return ["Storage: unavailable", False]
    free, total = u.free / 1024 ** 3, u.total / 1024 ** 3
    if on_vast() and not on_runpod():  # Vast's container disk: kept through a stop, gone when the instance is destroyed
        return [f"Storage: {free:.0f} GB free of {total:.0f} GB on /workspace", free < 40]
    if total > 10000:                # a network volume shows the host's whole pool, not its quota
        return ["Storage: /workspace is a network volume. Its size is set in RunPod and isn't visible from in "
                "here - check usage in the RunPod dashboard.", False]
    if total < 60:                   # container disk: the volume never mounted, and RunPod wipes it at a stop
        return [f"Storage: only {free:.0f} GB free of {total:.0f} GB - that looks like container disk, not your "
                "volume. Check the template's volume mount path is /workspace, or your files will vanish when the "
                "pod stops.", True]
    return [f"Storage: {free:.0f} GB free of {total:.0f} GB on /workspace", free < 40]


def gpu_env(env, prefs=None):
    """env with the GPU chosen in Preferences (cuda_device), as the desktop app runs everything: one set where Fizgig
    was started wins. Training, captions, Studio, Profiler and Extract all use it."""
    p = prefs if prefs is not None else load_prefs()
    want = str(p.get("cuda_device") or "").strip()
    if not want and p.get("helper_local_gpu") not in (None, ""):
        want = "0"                     # a second Fizgig has this computer's other GPU: this one keeps the first
    if want and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = want
    if env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip().isdigit():
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")      # a card number means the card nvidia-smi numbers so
    return env


def _progress_dict(upd):
    """The tracker's update as the page shows it (the desktop app sends the same from its own tracker)."""
    step, total = int(upd.get("step") or 0), int(upd.get("total_steps") or 0)
    return {"epoch": upd.get("epoch"), "total_epochs": upd.get("total_epochs"), "step": step, "total_steps": total,
            "epoch_step": upd.get("epoch_step"), "steps_per_epoch": upd.get("steps_per_epoch"),
            "speed": upd.get("speed_text") or "", "loss": upd.get("average_loss_text") or "",
            "eta": upd.get("eta_text") or "", "percent": 100.0 * min(step, total) / total if total else 0.0,
            "note": "", "lr": upd.get("lr_text") or "", "grad_norm": upd.get("grad_norm_text") or ""}


def _consume_resumed_pause(out_dir, *, lock_held=False):
    """Only remove the particular marker from which this run resumed."""
    with nullcontext() if lock_held else _lock:
        marker = _run.get("pending_pause_marker")
        if not marker:
            return
        path = os.path.join(out_dir, PAUSED_FILE)
        if _read_json(path) == marker:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                return  # keep it retryable after an intermittent file error
        _run["pending_pause_marker"] = None


def _resume_failed_before_training(out_dir):
    """Keep a rejected resume retryable and hold its queue just as on restart."""
    with _lock:
        marker = _run.get("pending_pause_marker")
    if not marker or _read_json(os.path.join(out_dir, PAUSED_FILE)) != marker:
        return False
    _restore_pause()
    with _lock:
        return _run["state"] == "paused"


_PROGRESSIVE_STEP = re.compile(
    r"\[FaPS\] Stage (?P<stage>\d+) · (?P<mp>\d+(?:\.\d+)?) MP · (?P<optimizer>Polaris-ME|Muon-ME) · "
    r"LR (?P<lr>[0-9.eE+-]+) · (?P<swap>\d+) blocks swapped"
)


def _resolution_handoff_plan(out_dir, epoch, models):
    """Rebuild only the newly active stage, using the just-published native state."""
    with _lock:
        values = dict(_run.get("values") or {})
        folder, name = _run["image_folder"], _run["lora"]
    checkpoint = launch.latest_state(out_dir, name)
    if not checkpoint:
        raise ValueError("The resolution handoff checkpoint is missing.")
    with open(os.path.join(checkpoint, "training_state.json"), encoding="utf-8") as handle:
        header = json.load(handle)
    if header.get("epoch") != epoch or header.get("mid_epoch") or not header.get("resolution_recipe"):
        raise ValueError("The resolution handoff did not publish its exact epoch-boundary state.")
    _, _, plan = _plan("krea2", values, folder, resume=checkpoint, models=models)
    if plan.problems:
        raise ValueError("; ".join(str(p) for p in plan.problems))
    if not plan.stages or plan.stages[-1].name != "Training":
        raise ValueError("The resolution handoff has no continuation command.")
    for d in plan.dirs:
        os.makedirs(d, exist_ok=True)
    for path, body in plan.files:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
    return plan


def _finish_stopped_attempt(out_dir, *, lock_held=False):
    """Acknowledge Stop only after the old watcher records its terminal result.
    Empty fresh attempts have no output ownership: remove only their history
    entry, never caches, logs, configuration files or trained outputs.
    """
    with nullcontext() if lock_held else _lock:
        run = _run
        hid, name = run.get("history_id"), run.get("lora")
        progress = run.get("progress")
        empty = False
        if (run.get("fresh_attempt") and hid and name and out_dir
                and not run.get("completed_training_steps")
                and not (progress or {}).get("step")):
            try:
                # Fail closed when we cannot inspect the output directory.
                with os.scandir(out_dir):
                    pass
                sample_dir = os.path.join(out_dir, "sample")
                if os.path.exists(sample_dir):
                    with os.scandir(sample_dir):
                        pass
                found = run_outputs(out_dir, name)
                empty = not any(found[k] for k in ("checkpoints", "states", "previews"))
            except OSError:
                pass
        history.end(hid, "stopped", progress)
        if empty:
            # Otherwise an old empty card could later claim a same-name retry's files.
            history.remove(hid)
        webqueue.on_run_ended("stopped", name, _queue_starter)
        run.update(proc=None, first_stage_pending=False, stop_before_spawn=False,
                   stage="", resume="", resume_mode="", retry_setup=empty)


def _run_stages(stages, out_dir, *, handoff_models=None):
    from fizgig.training.progress import TrainingProgressTracker, TrainingActivity
    activity = TrainingActivity()
    stages = list(stages)  # a checkpointed resolution handoff may append a new cache/training plan
    pilot_run = any(stage.name in ("FaPS training", "FaPS matched previews", "FaPS swap calibration") for stage in stages)

    def failed():
        if pilot_run:
            webqueue.hold("FaPS stopped after a failed stage. Check its log before continuing the comparison.")
        else:
            webqueue.on_run_ended("failed", _run.get("lora"), _queue_starter)

    append_log(f"\n=== Fizgig run, {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
    with _lock:
        # Stop can be accepted after Start returns but before this watcher
        # gets CPU time. Never resurrect that canceled launch.
        stopped_before_start = _run["state"] == "stopped"
        if not stopped_before_start:
            _run["state"] = "running"
        _run["progress"] = None
        tracker = TrainingProgressTracker(total_epochs(_run.get("values") or {}))
        _run["started_at"] = time.time()
        _run["training_at"] = None             # the Training stage's start (the run summary's Training time)
        _stats["vram_peak"] = 0                # this run's peak, not the server's
        _stats["shared_gpu_peak_bytes"] = None
    if stopped_before_start:
        _consume_resumed_pause(out_dir)
        append_log("\n■ Stopped before the first stage started.\n")
        _finish_stopped_attempt(out_dir)
        return
    push_notifications.emit("started", _run.get("lora"))
    for stage_index, stage in enumerate(stages, 1):
        with _lock:
            if _run["state"] == "stopped":
                # The watcher still owns the old, exited process until the
                # stopped history and queue transition have been recorded.
                _consume_resumed_pause(out_dir, lock_held=True)
                _finish_stopped_attempt(out_dir, lock_held=True)
                return
            _run["stage"] = stage.name
            _run["auto_swap_status"] = ""
            activity.reset()
            _run["validation_active"] = False
            _run["activity"] = ""
            if stage.name in ("Training", "FaPS training") and not _run.get("training_at"):
                _run["training_at"] = time.time()
                if _run.get("recaching"):
                    # the cache stages all exited 0: this run trains at what it asked for, so its record can say so
                    history.set_values(_run.get("history_id"), _run.get("values") or {})
            if str((_run.get("progress") or {}).get("note") or "").startswith("Caching"):
                _run["progress"] = None          # the last stage's cache count isn't this stage's
        stage_started = time.monotonic()
        heading = f"Stage {stage_index}/{len(stages)} · {stage.name}" if pilot_run else stage.name
        append_log(f"\n▶ {heading}\n")
        stage_started = time.monotonic()
        if stage.name == "Training":
            append_log("[training] Initializing trainer (starting Python and loading dependencies)...\n")
        try:
            with _lock:
                # Atomically claim the next stage and its subprocess. Stop must
                # not land between the old exited Popen and the next launch.
                skipped = _run["state"] == "stopped"
                if not skipped:
                    proc = _popen(stage.cmd, run_id=_run.get("history_id"))
                    _run.update(proc=proc, first_stage_pending=False)
        except OSError as e:
            append_log(f"✖ {stage.name} could not start: {e}\n" + _log_where())
            with _lock:
                _run.update(state="failed", proc=None, ended_at=time.time(), first_stage_pending=False)
            history.end(_run.get("history_id"), "failed", _run.get("progress"))
            push_notifications.emit("failed", _run.get("lora"))
            if not _resume_failed_before_training(out_dir):
                failed()
            return
        if skipped:
            _consume_resumed_pause(out_dir)
            append_log(f"\n■ Stopped before starting {stage.name}.\n")
            _finish_stopped_attempt(out_dir)
            return
        mem = oom.Watch()                       # GPU / system-RAM messages, and the Auto plan the trainer chose
        resolution_handoff = None
        for line in proc.stdout:
            append_log(line)
            if "Auto VRAM · " in line:
                with _lock:
                    _run["auto_swap_status"] = line.split("Auto VRAM · ", 1)[1].strip()[:160]
            if stage.name == "Training" and line.startswith("[resolution-stage] "):
                try:
                    placement = json.loads(line.split(" ", 1)[1])
                    with _lock:
                        _run["progressive_step"] = placement
                except ValueError:
                    pass
            if stage.name == "Training" and line.startswith("[resolution-handoff] "):
                try:
                    resolution_handoff = int(json.loads(line.split(" ", 1)[1])["epoch"])
                except (KeyError, TypeError, ValueError):
                    resolution_handoff = None
            if stage.name == "Training" and line.startswith("[resolution-edit] "):
                try:
                    ack = json.loads(line.split(" ", 1)[1])
                    changes, hid = None, None
                    with _lock:
                        pending_edit = _run.get("stage_edit") or {}
                        if ack.get("id") == pending_edit.get("id"):
                            _run["stage_edit"] = {k: v for k, v in ack.items() if k != "rows"}
                            from fizgig.krea2.stage_runtime import REQUEST
                            try:
                                os.remove(os.path.join(out_dir, REQUEST))
                            except OSError:
                                pass
                            if ack.get("ok"):
                                changes = {"RESOLUTION_STAGE_PLAN": ack["rows"], "RESOLUTION_STAGE_EDIT": -1}
                                _run["values"] = {**_run["values"], **changes}
                                hid = _run.get("history_id")
                    if changes and hid:
                        history.set_values(hid, changes)
                except (KeyError, TypeError, ValueError):
                    pass
            if stage.name == "Training" and line.startswith("[resolution-timing] "):
                try:
                    sample = json.loads(line.split(" ", 1)[1])
                    with _lock:
                        _run["stage_timings"] = (_run.get("stage_timings", []) + [sample])[-128:]
                except (TypeError, ValueError):
                    pass
            if pilot_run and line.startswith("[FaPS] "):
                placement = _PROGRESSIVE_STEP.fullmatch(line.strip())
                with _lock:
                    if placement and stage.name == "FaPS training":
                        _run["progressive_step"] = placement.groupdict()
                    _run["progress"] = {**(_run.get("progress") or _progress_dict({})),
                                        "note": line.removeprefix("[FaPS] ").strip()}
                continue  # Phase messages have their own format and must not replace training counts.
            previous_activity = activity.current
            if activity.consume(line):
                with _lock:
                    _run["activity"] = activity.current
                    _run["validation_active"] = "validation" in activity.stack
                    if previous_activity == "sampling" and "sampling" not in activity.stack:
                        p = _run.get("progress") or {}
                        if p.get("note") == "Making previews…":
                            _run["progress"] = {**p, "note": ""}
            _es = early_stop_note(line)
            if _es:
                with _lock:
                    _run["early_stop"] = _es
            mem.feed(line)
            try:
                upd = tracker.consume(line)
            except Exception:
                upd = None
            if upd:
                if stage.name == "Training" and upd.get("kind") in ("epoch_start", "training"):
                    with _lock:
                        _run["training_accepted"] = True
                    _consume_resumed_pause(out_dir)
                if upd.get("kind") == "preview" and upd.get("phase") == "complete":
                    push_notifications.emit("preview", _run.get("lora"))
                with _lock:
                    if upd.get("kind") in ("training", "epoch_start"):
                        _run["completed_training_steps"] = max(
                            int(_run.get("completed_training_steps") or 0), int(upd.get("step") or 0))
                    if upd.get("kind") == "cache":      # a cache stage's count: its own bar and line
                        n, total = upd["n"], upd["total"]
                        _run["progress"] = {**_progress_dict({}), "percent": 100.0 * n / total if total else 0.0,
                                            "note": f"Caching {upd['what']}: {n} of {total}"}
                    elif upd.get("kind") == "preview":
                        p = dict(_run.get("progress") or _progress_dict({}))
                        p["note"] = {"start": "Making previews…", "complete": ""}.get(upd.get("phase"), "")
                        _run["progress"] = p
                    elif upd.get("kind") == "epoch_start":
                        # The trainer reports the exact position at the start of
                        # each epoch. Preserve the last known loss/speed while
                        # its first, potentially long, replay step completes.
                        p = dict(_run.get("progress") or _progress_dict({}))
                        step, total = int(upd["step"]), int(upd["total_steps"])
                        p.update(epoch=upd["epoch"], total_epochs=upd["total_epochs"],
                                 step=step, total_steps=total,
                                 epoch_step=upd["epoch_step"], steps_per_epoch=upd["steps_per_epoch"],
                                 percent=100.0 * min(step, total) / total if total else 0.0, note="")
                        _run["progress"] = p
                    else:
                        _run["progress"] = _progress_dict(upd)
                        if upd.get("kind") == "training":
                            history.feed_loss(_run.get("history_id"), upd.get("epoch"), upd.get("average_loss_text"))
        ret = proc.wait()
        with _lock:
            activity.reset()
            _run["activity"] = ""
            _run["validation_active"] = False
            stopped = _run["state"] == "stopped"
        if stopped:
            _consume_resumed_pause(out_dir)
            append_log(f"\n■ Stopped during {stage.name}.\n")
            _finish_stopped_attempt(out_dir)
            return
        if ret != 0:
            kind = oom.classify(ret, mem)
            what = {"gpu": " - the GPU ran out of memory", "ram": " - system memory (RAM) ran out"}.get(kind, "")
            append_log(f"\n✖ {stage.name} failed (exit code {ret}){what}.\n" + _log_where())
            with _lock:
                _run.update(state="failed", proc=None, ended_at=time.time())
            history.end(_run.get("history_id"), "failed", _run.get("progress"))
            if kind and not pilot_run and _oom_recover(kind, stage.name, mem.plan):
                return                           # it carries on by itself: the queue waits for that run
            push_notifications.emit("oom" if kind else "failed", _run.get("lora"))
            if not _resume_failed_before_training(out_dir):
                failed()
            return
        if pilot_run:
            append_log(f"✔ {stage.name} finished · {time.monotonic() - stage_started:.1f}s\n")
        if stage.name == "Training":
            _consume_resumed_pause(out_dir)
            if resolution_handoff is not None:
                # The child has exited, so it cannot contend for VRAM with the
                # cache encoder. Keep the same run/history/queue identity.
                if os.path.exists(os.path.join(out_dir, ".pause_requested")) or _run.get("pause"):
                    break
                try:
                    if handoff_models is None:
                        raise ValueError("Unexpected resolution handoff outside the staged web runner.")
                    next_plan = _resolution_handoff_plan(out_dir, resolution_handoff, handoff_models)
                    with _lock:
                        _run["progressive_step"] = None
                        _run["progress"] = {**(_run.get("progress") or {}), "note": "Preparing next resolution…"}
                    stages.extend(next_plan.stages)
                    append_log(f"\n[resolution] Saved epoch {resolution_handoff}; preparing the next stage.\n")
                    for message in next_plan.console:
                        append_log(message + "\n")
                except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                    append_log(f"\n✖ Resolution handoff failed: {exc}. The saved state is retained.\n")
                    with _lock:
                        stopped = _run["state"] == "stopped"
                        _run.update(state="stopped" if stopped else "failed", proc=None, ended_at=time.time(),
                                    first_stage_pending=False, stop_before_spawn=False)
                    history.end(_run.get("history_id"), "stopped" if stopped else "failed", _run.get("progress"))
                    webqueue.on_run_ended("stopped" if stopped else "failed", _run.get("lora"), _queue_starter)
                    return
        if "cach" in stage.name.lower():
            append_log(f"[cache] {stage.name} process finished ({time.monotonic() - stage_started:.2f}s)\n")
            push_notifications.emit("cache", _run.get("lora"))
    paused = ((os.path.exists(os.path.join(out_dir, ".pause_requested")) or _run["pause"])
              and _run.get("family") != refmod.KEY                   # a RefMod finishes in one go
              and not _run.get("early_stop"))                        # an early stop finished the run
    if _run.get("early_stop"):              # the run card says which LoRA is the final one
        with _lock:
            _run["progress"] = {**(_run.get("progress") or _progress_dict({})), "note": _run["early_stop"]}
    if paused and not _record_pause(out_dir):
        append_log("\n[pause] No checkpoint or saved state was found after the pause, so there is nothing to resume "
                   "from: treating the run as ended.\n")
        paused = False
    with _lock:
        # Stop may arrive after the final stage's proc.wait() check but before
        # this terminal transition. Never overwrite an acknowledged Stop.
        stopped = _run["state"] == "stopped"
        if stopped:
            _run.update(proc=None, stage="", resume="", resume_mode="",
                        first_stage_pending=False, stop_before_spawn=True)
        else:
            if pilot_run and not paused:
                _run["progress"] = {**(_run.get("progress") or _progress_dict({})), "percent": 100.0, "note": ""}
            if (_run.get("stage_edit") or {}).get("pending"):
                _run["stage_edit"] = {"ok": False, "error": "The run ended before the edit could be applied."}
            _run.update(state="paused" if paused else "completed", proc=None, stage="", ended_at=time.time(),
                        first_stage_pending=False, stop_before_spawn=False)
    if stopped:
        # A Pause's state file may have been written moments before Stop landed.
        # Otherwise restart could incorrectly resurrect the stopped run as paused.
        try:
            os.remove(os.path.join(out_dir, PAUSED_FILE))
        except OSError:
            pass
        append_log("\n■ Stopped at the end of the final stage.\n")
        _finish_stopped_attempt(out_dir)
        return
    history.end(_run.get("history_id"), "paused" if paused else "finished", _run.get("progress"))
    push_notifications.emit("paused" if paused else "finished", _run.get("lora"))
    webqueue.on_run_ended("paused" if paused else "finished", _run.get("lora"), _queue_starter)
    if pilot_run and not paused:
        remaining = webqueue.status()["items"]
        if remaining:
            append_log(f"\n✔ {_run['lora']} complete. Next in queue · {remaining[0]['lora']} "
                       f"({len(remaining)} remaining)\n")
        else:
            append_log(f"\n✔ {_run['lora']} complete. FaPS queue finished.\n")
    else:
        append_log(("\n⏸ Restore point saved and training stopped. Resume continues from it.\n" if _run.get("save_stop")
                else "\n⏸ Paused. Resume continues from the saved state.\n") if paused else
               f"\n✔ Run complete. {_run['early_stop']}\n" if _run.get("early_stop") else "\n✔ Run complete.\n")
    from fizgig.web import helpers as _h
    if not paused and not webqueue.status()["items"] and not _h.moved_in_waiting(out_dir):
        from fizgig.web import pod_stop                    # the last run done: a pod can stop billing (a run moved
        pod_stop.maybe_start(load_prefs(), append_log)     # here waits until its computer has taken it back)


def _stage_eta(r):
    """No timing estimate until this run has observed a matching recipe."""
    from fizgig.krea2 import resolution_staging as staging, stage_runtime
    vals = r.get("values") or {}
    active = r.get("progressive_step") or {}
    samples = r.get("stage_timings") or []
    if (not vals.get("RESOLUTION_STAGING") or not samples or staging.PLAN_KEY not in vals or
            vals.get("LR_SCHEDULER", "constant") != "constant" or vals.get("ADAPTIVE_LR")):
        return None
    try:
        rows = staging.explicit_rows(vals)
        frozen, previous = 0, rows[0]["rank"]
        for row in rows:
            if row["rank"] != previous:
                frozen += previous[0]
                previous = row["rank"]
            row["frozen_rank"] = frozen
            row["swap"] = int(active["swap"])
            if not active.get("on_demand"):
                row["ema"] = None
                row["rank"] = None
            row["reinforce"] = float(vals.get("STAGE_REINFORCE") or 0) if row["mp"] < rows[0]["mp"] else 0
        completed = max([int(active.get("epoch", 1))-1] + [int(s["epoch"]) for s in samples])
        return stage_runtime.estimate_remaining(rows, samples, completed=completed)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _perf_status(r):
    """The run card's CPU / GPU / disk readout: the trainer's .perf_<name>.json (training/perf_watch.py) for the run
    on show - live while it trains, its summary after. None when there's none from this run."""
    out, name = r.get("output_dir") or "", r.get("lora") or ""
    if not out or not name:
        return None
    from fizgig.training import perf_watch
    path = perf_watch.file_for(out, name)
    try:
        if os.path.getmtime(path) < float(r.get("started_at") or 0) - 5:     # an earlier run's
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return None


def early_stop_note(line):
    """The trainer's early-stop line ("[early stop] Final LoRA = best validation, step S (epoch E): name") -> the
    run card's note, or ""."""
    m = re.search(r"\[early stop\] Final LoRA = best validation, step (\d+) \(epoch (\d+)\)", line)
    return (f"Stopped early: validation stopped improving. Final LoRA = the best check, step {m.group(1)} "
            f"(epoch {m.group(2)}).") if m else ""


def _stop_and_wait(timeout=20.0):
    """Stop the run (if one is training) and wait until its record says so - before the server goes away."""
    if not _stop():
        return False
    deadline = time.monotonic() + timeout
    while True:
        with _lock:
            if _run.get("proc") is None and not _stop_pending(_run):
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


def _vesper_values(vals):
    from fizgig.training.vesper import is_candidate
    return is_candidate((vals or {}).get("OPTIMIZER_TYPE"), (vals or {}).get("OPTIMIZER_ARGS"))


def _save_stop(out, stage, fam, vals, saving):
    """Pause's second press (its button reads Save & stop then): the trainer saves a full restore point after the
    current step (`.savestop_now`, as Save now's request) and exits; the run ends paused, so Resume carries on from
    there. A restore point that can't be saved leaves `.savestop_failed` (why): the run trains on and still pauses at
    the epoch's end."""
    if _vesper_values(vals):
        return {"error": "Vesper-ME pauses at an epoch boundary; mid-epoch Save & stop is not supported."}
    if saving:
        return {"ok": True}
    if stage != "Training":
        return {"error": "Save & stop works once training has started. The run still pauses at the end of its first "
                         "epoch."}
    desc = get_family(fam)
    if desc is not None and vals and form._kind(desc, vals) == "finetune":
        return {"error": "A fine-tune can only stop at a whole rotation, which the first Pause already does."}
    try:
        os.remove(os.path.join(out, ".savestop_failed"))
    except OSError:
        pass
    open(os.path.join(out, ".savestop_now"), "w").close()
    with _lock:
        _run.update(save_stop=True, save_stop_note="")
    append_log("\n⏹ Saving restore point, then stopping… (after the current training step)\n")
    return {"ok": True}


def _save_stop_check(r):
    """/api/run: a Save & stop the trainer couldn't save is over - its reason for the run line, the button back."""
    if not r.get("save_stop") or not r.get("output_dir"):
        return
    p = os.path.join(r["output_dir"], ".savestop_failed")
    try:
        with open(p, encoding="utf-8") as f:
            why = f.read().strip()
        os.remove(p)
    except OSError:
        return
    with _lock:
        _run.update(save_stop=False, save_stop_note=why or "the restore point couldn't be saved")
    r.update(save_stop=False, save_stop_note=_run["save_stop_note"])


def _stop_pending(run):
    """A claimed Stop is not yet fully acknowledged by the stage watcher."""
    return run.get("state") == "stopped" and (
        run.get("proc") is not None or bool(run.get("stop_before_spawn")))


def _stop():
    with _lock:
        proc = _run["proc"]
        if _run["state"] not in ("starting", "running"):
            return False
        if proc is None:
            if _run["state"] != "starting" and not _run.get("first_stage_pending"):
                return False
            _run.update(state="stopped", ended_at=time.time(), stop_before_spawn=True)
            return True
        # A stage subprocess can exit just before the watcher clears it and
        # starts the next stage. Stop must still claim the run in that gap.
        alive = proc.poll() is None
        _run["state"] = "stopped"
        _run["ended_at"] = time.time()
        if not alive:
            return True              # the watcher will acknowledge it; no PID is alive to kill
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, **_NO_WINDOW)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            proc.terminate()
    return True


def _stop_paused():
    """Stop paused run (#348): the paused run ends here, so the queue can start. Its saves stay, and its record reads
    stopped, so Continue on its card in Runs & outputs carries it on later. False if no run is paused."""
    with _lock:
        if _run["state"] != "paused" or _run["proc"] is not None or not _run.get("resume"):
            return False
        lora, out_dir = _run.get("lora") or "", _run.get("output_dir") or ""
        _run.update(state="stopped", resume="", resume_mode="", ended_at=time.time(), retry_setup=False)
    try:
        os.remove(os.path.join(out_dir, PAUSED_FILE))
    except OSError:
        pass
    history.stop_paused(lora, out_dir)
    append_log("\n■ Paused run stopped. Its saves are kept: Continue on its card in Runs & outputs carries it on.\n")
    webqueue.on_run_ended("stopped", lora, _queue_starter)
    return True


# ---- uploads: a training folder sent from the browser's computer ------------------------------------------------
# what the trainers read (dataset/image_dataset.py: pictures, .mp4 clips, songs) + captions, ACE-Step's .json song
# details and zips. Not .gif / .webm: nothing trains on them.
UPLOAD_EXTS = (MEDIA - {".gif", ".webm"}) | {".txt", ".caption", ".json", ".zip"}
UPLOAD_DEFAULT = os.path.join(BASE_DIR, "training_data")     # when Preferences has no input folder set
UPLOAD_FILES = os.path.join(BASE_DIR, "uploads")              # single files: a context LoRA, a test photo
UPLOAD_FILE_EXTS = (UPLOAD_EXTS - {".zip"}) | {".safetensors", ".onnx", ".pt"}  # single detector files, never dataset media


def uploads_root() -> str:
    """Where uploaded folders go: the desktop's Preferences > Input Directories folder (a pod sets it to
    /workspace/datasets), else training_data/ inside Fizgig."""
    return pref_path(load_prefs(), "input_dataset_dir") or UPLOAD_DEFAULT


def _tidy_upload_name(name) -> str:
    """The name with what a file can't be called on every system replaced (Act 1: Intro.wav -> Act 1_ Intro.wav),
    the same way for a song and its caption / lyrics / .json files, so they still pair up."""
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", str(name or "")).strip()
    return name.rstrip(". ")


def _upload_name(name, what) -> str:
    """One plain name, kept as it is ("Don't Stop (Live) #1.wav" is fine): no folders, no '..', nothing hidden, and
    nothing Windows can't store, so every upload stays inside uploads_root()."""
    name = str(name or "").strip()
    bad = (not name or name.startswith(".") or name.endswith((".", " "))
           or re.search(r'[/\\<>:"|?*\x00-\x1f]', name)
           or os.path.splitext(name)[0].upper() in _WIN_RESERVED)
    if bad:
        raise ValueError(f"{what} {name!r}: names can't contain / \\ < > : \" | ? *, start with a dot, or end "
                         f"with a dot or space.")
    return name


_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


_PIC = set(_TRAINING_PICTURES)
_SONG = {".wav", ".mp3", ".flac", ".m4a"}


_AUDIO = {".wav", ".mp3", ".flac", ".m4a"}
_IMAGES = _TRAINING_PICTURES | {".gif"}


def _audio_seconds(path):
    """A song's length from its header (soundfile when installed, else a WAV's own header), or None."""
    try:
        import soundfile
        return float(soundfile.info(path).duration)
    except Exception:
        pass
    if path.lower().endswith(".wav"):
        try:
            import wave
            with wave.open(path) as w:
                return w.getnframes() / float(w.getframerate())
        except Exception:
            return None
    return None


# a preview: <run>_e<epoch>_<prompt>_<time>_<seed>[_s<strength %>].<ext> (families/train.py)
_SAMPLE_NAME = re.compile(r"^(?P<run>.+)_e(?P<epoch>\d{6})_(?P<idx>\d{2})_\d+_\d+(?:_s(?P<s>\d{3}))?\.\w+$")


def preview_labels(mode) -> dict:
    """{epoch: the line over that epoch's enlarged previews} from the run's record (rounds) and its family's words
    (description preview_labels); {} for a family that declares none or a run from before the record."""
    if not isinstance(mode, dict):
        return {}
    desc = get_family(mode.get("family", ""))
    words = dict(getattr(desc, "preview_labels", ()) or ())
    out = {}
    for ep, r in (mode.get("rounds") or {}).items():
        line = words.get("checkpoint" if r.get("checkpoint") else "look" if r.get("look") else "base", "")
        if r.get("turbo") and words.get("turbo"):
            line = (words["turbo"] + " " + line).strip()
        if r.get("small"):                       # Faster, smaller previews (a card under 20 GB)
            line = (line + f" Rendered smaller ({r['small']}) to save time, so softer than full size.").strip()
        if r.get("helper"):                      # a helper rendered the round (web/helpers.py)
            line = (line.rstrip(".") + f" · rendered on {r['helper']}" if line else f"Rendered on {r['helper']}")
        if line:
            out[str(ep)] = line
    return out


def sample_info(name) -> dict:
    """What a preview's name says: its run, epoch, prompt number and strength (None = full)."""
    m = _SAMPLE_NAME.match(name)
    if not m:
        return {}
    return {"run": m.group("run"), "epoch": int(m.group("epoch")), "idx": int(m.group("idx")),
            "strength": int(m.group("s")) / 100.0 if m.group("s") else None}


def run_prompts(out_dir, name) -> list:
    """The preview prompts the newest run of this name in this folder used (its recorded settings), in order."""
    norm = lambda p: os.path.normcase(os.path.abspath(p or "."))
    for r in history.runs():
        if (r.get("lora") or "") == name and norm(r.get("output_dir")) == norm(out_dir):
            text = str((r.get("values") or {}).get("SAMPLE_PROMPT") or "")
            from fizgig.families.sample_prompts import prompt_entries
            return [text for text, _ in prompt_entries(text)]
    return []


_SAMPLE_STAMP = re.compile(r"_e\d{6}_\d{2}_(\d{14})_\d+(?:_s\d{3})?\.\w+$")


def round_prompts(sample_dir, name) -> list:
    """The preview rounds the trainer recorded as they started ([[epoch, "YYYYmmddHHMMSS", [prompt, ...]], ...],
    oldest first); [] for runs from before it did."""
    try:
        with open(os.path.join(sample_dir, f".prompts_{name}.json"), encoding="utf-8") as f:
            data = json.load(f)
        rounds = data.get("rounds") if isinstance(data, dict) else None
        return [r for r in rounds if isinstance(r, list) and len(r) == 3 and isinstance(r[2], list)] \
            if isinstance(rounds, list) else []
    except (OSError, ValueError):
        return []


def picture_prompt(rounds, name, epoch, idx):
    """The prompt a preview was made with: its epoch's round that started last at or before the picture's own time
    stamp (in its name), or None (an older run, or a picture from before rounds were recorded)."""
    m = _SAMPLE_STAMP.search(name or "")
    if not m or epoch is None or idx is None:
        return None
    best = None
    for e, ts, prompts in rounds:
        if e == epoch and str(ts) <= m.group(1) and (best is None or str(ts) >= str(best[1])):
            best = (e, ts, prompts)
    return str(best[2][idx]) if best and 0 <= idx < len(best[2]) else None


def epoch_prompts(sample_dir, name) -> dict:
    """The prompts each epoch's previews used, as the trainer recorded them ({"4": [prompt, ...]}); {} for runs from
    before it recorded them, which show the run's settings instead."""
    try:
        with open(os.path.join(sample_dir, f".prompts_{name}.json"), encoding="utf-8") as f:
            data = json.load(f)
        return ({str(k): list(v) for k, v in data.items() if str(k).isdigit() and isinstance(v, list)}
                if isinstance(data, dict) else {})
    except (OSError, ValueError):
        return {}


def _caption_media_filter(names, family):
    """Which of a folder's files the family trains on: an image family's captions list leaves out the folder's
    recordings and clips. A song's waveform picture and a clip's still and sound stay, for their cards."""
    try:
        desc = _files_family(family) if family else None
    except Exception:
        desc = None
    if desc is None:
        return lambda n: True
    media = set(desc.media)
    stems = lambda exts: {os.path.splitext(n)[0] for n in names if os.path.splitext(n)[1].lower() in exts}
    clip_stems = stems({".mp4"}) if "clip" in media else set()
    song_stems = stems(_AUDIO) if "voice" in media else set()

    def keep(n):
        stem, e = os.path.splitext(n)
        e = e.lower()
        if stem in clip_stems:
            return True
        if e in _AUDIO:
            return "voice" in media
        if e in (".mp4", ".webm"):
            return "clip" in media
        return "photo" in media or stem in song_stems
    return keep


def pair_songs(entries, include_duration=True):
    """[(name, path, extra), ...] with each song given the picture of the same name beside it (its waveform) and
    its length, and those pictures left out as items of their own. A clip preview (MiniMax H3: <stem>.mp4 with its
    middle frame as <stem>.png and its sound as <stem>.wav) is the one video, the picture its poster."""
    stems_with_clip = {os.path.splitext(n)[0] for n, _, _ in entries if os.path.splitext(n)[1].lower() == ".mp4"}
    stems_with_song = {os.path.splitext(n)[0] for n, _, _ in entries if os.path.splitext(n)[1].lower() in _AUDIO}
    pics = {os.path.splitext(n)[0]: p for n, p, _ in entries if os.path.splitext(n)[1].lower() in _IMAGES}
    out = []
    for n, p, extra in entries:
        stem, ext = os.path.splitext(n)
        ext = ext.lower()
        if stem in stems_with_clip and ext != ".mp4":
            continue                                 # the clip's own still and sound: inside its video
        if ext in _IMAGES and stem in stems_with_song:
            continue                                 # shown on its song's card
        item = {"name": n, "path": p, **extra}
        if ext == ".mp4" and pics.get(stem):
            item["image"] = pics[stem]               # the clip's poster
        if ext in _AUDIO:
            item["image"] = pics.get(stem)
            if include_duration:
                item["duration"] = _audio_seconds(p)
        out.append(item)
    return out


def _media_size(path):
    """Read upright dimensions once on a persistent index miss."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _AUDIO:
        return None
    try:
        if ext in _IMAGES:
            from PIL import Image
            from fizgig.utils.upright import upright_size
            with Image.open(path) as im:
                return list(upright_size(im, path))
        import cv2
        cap = cv2.VideoCapture(path)
        try:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return [w, h] if w and h else None
        finally:
            cap.release()
    except Exception:
        return None


REMOVED_DIR = "removed"           # the desktop's Remove folder


def remove_from_dataset(folder, name, ext):
    """Move a picture, captions and masks out of the dataset as one recoverable action.

    A mask can be beside the picture or in masks/. Record its original relative
    path and roll back earlier moves if any later move or journal write fails.
    """
    from fizgig.web import removed_images

    folder = os.path.abspath(folder)
    if not isinstance(name, str) or os.path.basename(name) != name or name in ("", ".", ".."):
        raise ValueError("Choose a file in the training folder.")
    src = os.path.join(folder, name)
    if not os.path.isfile(src):
        raise ValueError("That file isn't in the training folder.")
    stem, fext = os.path.splitext(name)
    sources = [(name, src)]
    for cext in {ext or ".txt", ".txt"}:
        path = os.path.join(folder, stem + cext)
        if os.path.isfile(path):
            sources.append((os.path.basename(path), path))
    if fext.lower() in _AUDIO:
        sources += [(n, os.path.join(folder, n)) for n in os.listdir(folder)
                    if os.path.splitext(n)[0] == stem and
                    os.path.splitext(n)[1].lower() in _IMAGES and
                    os.path.isfile(os.path.join(folder, n))]
    mask = mask_for_stem(folder, stem)
    if mask and os.path.isfile(mask):
        relative = os.path.relpath(mask, folder).replace(os.sep, "/")
        if not (os.path.basename(mask) == relative or relative == "masks/" + os.path.basename(mask)):
            raise ValueError("Mask is outside the dataset's picture or masks folder.")
        sources.append((relative, mask))
    dest = os.path.join(folder, REMOVED_DIR)
    os.makedirs(dest, exist_ok=True)
    moved, completed = [], []
    try:
        for original, source in sources:
            filename = os.path.basename(source)
            target, k = os.path.join(dest, filename), 2
            while os.path.exists(target):
                base, suffix = os.path.splitext(filename)
                target, k = os.path.join(dest, f"{base} ({k}){suffix}"), k + 1
            os.replace(source, target)
            moved.append([original, os.path.basename(target)])
            completed.append((source, target))
        if not removed_images.record(folder, moved):
            raise OSError("Could not save the dataset removal journal.")
    except Exception:
        failures = []
        for source, target in reversed(completed):
            try:
                if os.path.exists(target):
                    os.replace(target, source)
            except OSError as exc:
                failures.append(f"{os.path.basename(source)}: {exc}")
        if failures:
            raise RuntimeError("Dataset removal failed and rollback is incomplete: " +
                               "; ".join(failures))
        raise
    return moved


def restore_to_dataset(folder, moved):
    """Undo a journaled removal without overwriting anything in the live dataset."""
    from fizgig.web import removed_images

    folder = os.path.abspath(folder)
    pairs = removed_images._clean_pairs(moved)
    if not isinstance(moved, list) or len(pairs) != len(moved):
        raise ValueError("Invalid dataset restoration names.")
    back = []
    for original, stored in pairs:
        src = os.path.join(folder, REMOVED_DIR, stored)
        dst = os.path.join(folder, *original.split("/"))
        if os.path.isfile(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(src, dst)
            back.append(original)
    try:
        removed_images.reconcile(folder, pairs, back)
    except Exception:
        logger.exception("Could not update removal journal")
    return back

# Thumbnail/preview decoding is CPU-intensive. Keep a bounded RAM hot cache,
# and a larger persistent on-disk cache so returning to a dataset, revisiting
# old rail items, and restarting Fizgig do not decode large originals again.
# The key includes size and nanosecond mtime: the 320px rail image must never
# be mistaken for a 1600px preview, and edits invalidate both automatically.
_thumbs: dict = {}  # (path, mtime_ns, file_size, max_edge) -> encoded bytes
_thumbs_lock = threading.Lock()
_thumb_slots = threading.BoundedSemaphore(3)
_THUMB_RAM_LIMIT = 96 * 1024 * 1024
_THUMB_DISK_LIMIT = 512 * 1024 * 1024
_thumb_cache_written = 0
_thumb_prune_lock = threading.Lock()


def _thumb_disk_path(key):
    # Hashed names avoid leaking external image paths into the cache directory.
    digest = hashlib.sha256(("thumb-v5|" + repr(key)).encode("utf-8")).hexdigest()
    return os.path.join(user_file("thumb_cache"), digest + ".bin")


def _prune_thumb_disk_cache():
    """Amortized disk eviction runs outside the HTTP request thread."""
    if not _thumb_prune_lock.acquire(blocking=False):
        return
    try:
        try:
            files = [(e.stat().st_mtime_ns, e.stat().st_size, e.path)
                     for e in os.scandir(user_file("thumb_cache")) if e.is_file() and e.name.endswith(".bin")]
        except OSError:
            return
        size = sum(x[1] for x in files)
        if size <= _THUMB_DISK_LIMIT:
            return
        target = int(_THUMB_DISK_LIMIT * .75)
        for _mtime, n, path in sorted(files):
            if size <= target:
                break
            try:
                os.remove(path)
                size -= n
            except OSError:
                pass
    finally:
        _thumb_prune_lock.release()


def _thumb(path, size=320):
    """Serve a cached, display-sized image, without repeated full-res PIL decodes."""
    global _thumb_cache_written
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size, int(size))
    except OSError:
        return None
    with _thumbs_lock:
        cached = _thumbs.pop(key, None)
        if cached is not None:
            _thumbs[key] = cached  # LRU, a visible tile wins over old lookahead
            return cached

    disk_path = _thumb_disk_path(key)
    try:
        with open(disk_path, "rb") as stream:
            data = stream.read()
        if not data.startswith((b"\x89PNG", b"\xff\xd8")):
            data = None
    except OSError:
        data = None
    if data is None:
        try:
            import io
            from PIL import Image
            with _thumb_slots:
                # Another thread may have filled the file while we waited for
                # a decoder. Avoid duplicating the expensive original read.
                try:
                    with open(disk_path, "rb") as stream:
                        data = stream.read()
                    if not data.startswith((b"\x89PNG", b"\xff\xd8")):
                        data = None
                except OSError:
                    pass
                if data is None:
                    with Image.open(path) as im:
                        im.draft("RGB", (size * 2, size * 2))
                        from fizgig.utils.upright import thumbnail_display
                        im = thumbnail_display(im)
                        im.thumbnail((size, size))
                        buf = io.BytesIO()
                        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                            im = im.convert("RGBA")
                            if im.getextrema()[3][0] < 255:
                                im.save(buf, "PNG")
                        if not buf.tell():
                            im.convert("RGB").save(buf, "JPEG", quality=84)
                        data = buf.getvalue()
                    try:
                        os.makedirs(os.path.dirname(disk_path), exist_ok=True)
                        temp_path = disk_path + "." + secrets.token_hex(6) + ".tmp"
                        try:
                            with open(temp_path, "wb") as stream:
                                stream.write(data)
                            os.replace(temp_path, disk_path)
                        finally:
                            if os.path.exists(temp_path):
                                os.remove(temp_path)
                        with _thumbs_lock:
                            _thumb_cache_written += 1
                            prune = _thumb_cache_written % 64 == 0
                        if prune:
                            threading.Thread(target=_prune_thumb_disk_cache, daemon=True).start()
                    except OSError:
                        pass  # disk cache is optional; never break an image load
        except Exception:
            return None
    with _thumbs_lock:
        _thumbs[key] = data
        # Bounded across both tiny thumbnails and larger center previews.
        memory = sum(len(payload) for payload in _thumbs.values())
        while len(_thumbs) > 400 or memory > _THUMB_RAM_LIMIT:
            _old_key, old_data = next(iter(_thumbs.items()))
            del _thumbs[_old_key]
            memory -= len(old_data)
    return data


_RELEASE = []


def _newest_release(git):
    """(tag, commit) of the newest Fizgig Advanced release tag (advanced-X.Y[.Z]) on origin, asked once per run; None
    when it can't be reached. A pod clones one commit with no tags, so its About box would otherwise show only a
    branch and a commit. Upstream's vX.Y.Z tags aren't this fork's releases (update_check.release_key)."""
    if not _RELEASE:
        from fizgig.web.update_check import release_key
        best = None
        for line in git("ls-remote", "--tags", "origin").splitlines():
            sha, _, ref = line.partition("\t")
            m = re.fullmatch(r"refs/tags/([^\^]+)(\^\{\})?", ref.strip())
            key = release_key(m.group(1)) if m else None
            if key is None:
                continue
            if best is None or key > best[0] or (key == best[0] and m.group(2)):   # ^{} = the tag's own commit
                best = (key, m.group(1), sha)
        _RELEASE.append(best[1:] if best else None)
    return _RELEASE[0]


def about_info() -> dict:
    """The About box's facts, as the desktop's: the running version and how this install updates."""
    def git(*a):
        try:
            r = subprocess.run(["git", *a], cwd=BASE_DIR, capture_output=True, text=True, timeout=5, **_NO_WINDOW)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""
    v = git("describe", "--tags", "--always")
    if v and "v" not in v.split("-")[0] and not v.startswith("advanced-"):   # a tagless checkout (a pod's clone)
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        if branch and branch != "HEAD":
            v = f"{branch} @ {v}"
        rel = _newest_release(git)                    # the release number, from GitHub's tags (the clone has none)
        if rel:
            v = rel[0] if rel[1] == git("rev-parse", "HEAD") else f"{rel[0]} + later changes ({v})"
    rocm = os.environ.get("FIZGIG_GPU_BACKEND", "").lower() == "rocm"
    if on_pod():
        how = ("Fizgig updates itself every time this rented GPU starts again - stop and start the pod (RunPod) or "
               "restart the instance (Vast.ai) to get the latest.")
    elif os.name == "nt":
        how = f"To update: close Fizgig and run {'update_fizgig_rocm.bat' if rocm else 'update_fizgig.bat'}."
    else:
        how = ("To update: stop Fizgig (and its service, if it runs as one), then in the Fizgig folder run "
               "venv/bin/python update_fizgig.py" + (" --rocm" if rocm else "") + ", and start it again.")
    return {"version": v or "unknown", "update": how, "commit": git("rev-parse", "HEAD")}  # the app window: same code?


def _sweep_parts(folder, entries):
    """An upload abandoned a day ago leaves a hidden .name.part (it can be GBs): cleared when the folder is listed."""
    for e in entries:
        if e.name.startswith(".") and e.name.endswith(".part"):
            try:
                if time.time() - e.stat().st_mtime > 86400:
                    os.remove(e.path)
            except OSError:
                pass


def _settled(entry, names) -> bool:
    """A file whole on disk, not one still arriving (an upload's .part beside it, or written in the last few seconds):
    a tile's thumbnail of a half-written picture comes out broken."""
    if f".{entry.name}.part" in names or f"{entry.name}.part" in names:
        return False
    try:
        return time.time() - entry.stat().st_mtime > 10
    except OSError:
        return False


RECENT_KEEP = 12                            # the training folders from elsewhere the Start tab remembers


def remember_folder(path):
    """A training folder you picked: first in the list of recent ones (last_used recent_folders), so the Start tab's
    Your training data shows it even when it lives outside the training data folder."""
    path = str(path or "").strip()
    if not path:
        return
    d = load_last_used()
    key = os.path.normcase(os.path.abspath(path))
    old = [p for p in (d.get("recent_folders") or []) if isinstance(p, str)
           and os.path.normcase(os.path.abspath(p)) != key]
    update_last_used({"recent_folders": [path] + old[:RECENT_KEEP - 1],      # picked again: on the list again
                      "hidden_folders": [h for h in (d.get("hidden_folders") or []) if h != key]})


def forget_folder(path):
    """The tile's x: off Your training data (its files stay). Hidden, not only dropped from the recent ones - a past
    run's training folder came straight back from the run history (#266) - until it's picked again."""
    key = os.path.normcase(os.path.abspath(str(path or "")))
    d = load_last_used()
    update_last_used({"recent_folders": [p for p in (d.get("recent_folders") or []) if isinstance(p, str)
                                         and os.path.normcase(os.path.abspath(p)) != key],
                      "hidden_folders": [h for h in (d.get("hidden_folders") or []) if h != key] + [key]})


def _elsewhere_folders(root) -> list:
    """Training folders you've used that aren't inside the training data folder: the one picked now, the recent ones,
    and those of past runs (a Fizgig 7 install's datasets, wherever they are)."""
    d = load_last_used()
    cand = [d.get("image_folder"), d.get("image_folder2")] + list(d.get("recent_folders") or [])
    try:
        cand += [r.get("image_folder") for r in history.runs()[:60]]
    except Exception:
        pass
    inside = os.path.normcase(os.path.abspath(root)) + os.sep
    seen, out = set(d.get("hidden_folders") or []), []          # the ones taken off the list (forget_folder)
    for p in cand:
        if not isinstance(p, str) or not p.strip():
            continue
        k = os.path.normcase(os.path.abspath(p))
        if k in seen or (k + os.sep).startswith(inside) or not os.path.isdir(p):
            continue
        seen.add(k)
        out.append(p)
    return out


def list_datasets() -> dict:
    """The folders in the training data folder (uploads_root()), and the training folders you've used from anywhere
    else (marked elsewhere), newest first: what each holds (pictures, clips, songs, how many have a caption), when
    it last changed, and up to four pictures for its tile."""
    root = uploads_root()
    out = []
    try:
        folders = [(e.path, e.name, False) for e in os.scandir(root) if e.is_dir() and not e.name.startswith(".")]
    except OSError:
        folders = []
    folders += [(p, os.path.basename(os.path.normpath(p)) or p, True) for p in _elsewhere_folders(root)]
    for path, name, elsewhere in folders:
        pics = clips = songs = captioned = 0
        thumbs, newest = [], 0.0
        try:
            entries = list(os.scandir(path))
        except OSError:
            continue
        names = {e.name for e in entries}
        song_stems = {os.path.splitext(n)[0] for n in names if os.path.splitext(n)[1].lower() in _SONG}
        waves = []
        for e in entries:
            if not e.is_file():
                continue
            stem, ext = os.path.splitext(e.name)
            ext = ext.lower()
            if ext in _PIC and stem in song_stems:     # a song's waveform: its tile picture, not a training picture
                if len(waves) < 4:
                    waves.append(e.path)
                continue
            kind = "pic" if ext in _PIC else "clip" if ext == ".mp4" else "song" if ext in _SONG else ""
            if not kind or is_mask_file(e.name):          # photo-masklabel.png: photo.png's mask, not a picture
                continue
            pics += kind == "pic"
            clips += kind == "clip"
            songs += kind == "song"
            captioned += any(stem + c in names for c in (".txt", ".caption"))
            try:
                newest = max(newest, e.stat().st_mtime)
            except OSError:
                pass
            if kind == "pic" and len(thumbs) < 4 and _settled(e, names):
                thumbs.append(e.path)
        if not elsewhere:
            _sweep_parts(path, entries)
        # its sub-folders' pictures: trained on only with the Start tab's Include sub-folders
        subs = launch.subfolders(path) if any(e.is_dir() and not e.name.startswith(".") for e in entries) else []
        sub_items = sum(launch._media_count(f) for _r, f in subs)
        if not thumbs and not waves and subs:   # every picture in sub-folders: the tile shows theirs, one per folder first
            per = []
            for _r, f in subs[:8]:
                try:
                    es = list(os.scandir(f))
                except OSError:
                    continue
                ns = {e.name for e in es}
                per.append([e.path for e in es if e.is_file() and os.path.splitext(e.name)[1].lower() in _PIC
                            and not is_mask_file(e.name) and _settled(e, ns)][:4])
            for i in range(4):
                thumbs += [ps[i] for ps in per if len(ps) > i][:4 - len(thumbs)]
        if pics + clips + songs + sub_items:
            out.append({"name": name, "path": path, "pictures": pics, "clips": clips, "songs": songs,
                        "captioned": captioned, "time": newest, "thumbs": thumbs or waves, "elsewhere": elsewhere,
                        "sub_items": sub_items, "sub_folders": len(subs)})
    out.sort(key=lambda x: -x["time"])
    return {"root": root, "datasets": out[:300], "total": len(out)}


def _upload_top(dest, single):
    """The training folder an upload went into: its top folder when a file went into one of its sub-folders."""
    if single:
        return dest
    root = uploads_root()
    rel = os.path.relpath(dest, root)
    return os.path.join(root, rel.split(os.sep)[0]) if not rel.startswith("..") else dest


def _upload_target(folder, name, single):
    """(name, ext, the folder it goes into, its half-written .part) - every check an upload goes through."""
    name = _upload_name(name, "File name")
    ext = os.path.splitext(name)[1].lower()
    if single:
        if ext not in UPLOAD_FILE_EXTS:
            raise ValueError(f"{name}: not a LoRA (.safetensors), detector (.onnx or .pt), picture, clip or song.")
        dest = UPLOAD_FILES
    else:
        # "name/sub/folder": a folder upload that keeps its sub-folders (Include sub-folders)
        folder = "/".join(_upload_name(p, "Folder name") for p in str(folder or "").split("/"))
        if ext not in UPLOAD_EXTS:
            raise ValueError(f"{name}: Fizgig doesn't train on {ext or 'this'} files. It takes pictures, .mp4 clips, "
                             f"songs (.wav .mp3 .flac .m4a), caption .txt files, .json song details and .zip files.")
        dest = os.path.join(uploads_root(), *folder.split("/"))
    return name, ext, dest, os.path.join(dest, f".{name}.part")


def upload_status(folder, name, single, size, mtime=None):
    """For a resumed upload: how much of the file is already here (its .part), or done (the file itself: the same
    size and the same modified time - an edited caption of the same length is sent again), so the page sends only
    the rest - or nothing."""
    name, ext, dest, tmp = _upload_target(folder, name, single)
    final = os.path.join(dest, name)
    same_time = mtime is not None and os.path.isfile(final) and abs(os.path.getmtime(final) - mtime) < 2
    if ext != ".zip" and os.path.isfile(final) and os.path.getsize(final) == size and same_time:
        return {"have": size, "done": True, "path": final, "folder": _upload_top(dest, single)}
    have = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
    return {"have": have if have <= size else 0, "done": False}


def save_chunk(folder, name, rfile, length, offset, total, single=False, mtime=None):
    """One piece of a file at `offset` (a big upload goes up in pieces, so a dropped connection costs one piece, not
    the file); the last piece finishes it exactly as a whole-file upload. A piece that doesn't follow on from what
    is here is refused with what is here, so the page carries on from there."""
    name, ext, dest, tmp = _upload_target(folder, name, single)
    os.makedirs(dest, exist_ok=True)
    have = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
    if offset != (0 if offset == 0 else have):
        return {"resync": have}
    left = length
    with open(tmp, "wb" if offset == 0 else "r+b") as f:
        f.seek(offset)
        f.truncate()
        while left > 0:
            chunk = rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    if left:
        return {"resync": os.path.getsize(tmp)}       # cut off mid-piece: what arrived stays, the page resends the rest
    if offset + length < total:
        return {"have": offset + length}
    done = _finish_upload(name, ext, dest, tmp, single)
    if mtime is not None and ext != ".zip":            # it keeps its own modified time, as a copied file does
        try:
            os.utime(os.path.join(dest, name), (mtime, mtime))
        except OSError:
            pass
    return done


def _save_upload(folder, name, rfile, length, single=False) -> dict:
    """A whole file in one request, into a folder under uploads_root() (training data), or `single`: one file into
    <Fizgig>/uploads."""
    name, ext, dest, tmp = _upload_target(folder, name, single)
    os.makedirs(dest, exist_ok=True)
    left = length
    try:
        with open(tmp, "wb") as f:
            while left > 0:
                chunk = rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
    except OSError:
        left = left or 1
    if left:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise ValueError(f"{name}: the upload was cut off. Upload it again.")
    return _finish_upload(name, ext, dest, tmp, single)


def _finish_upload(name, ext, dest, tmp, single):
    """The arrived file put in place: a zip unpacked (what it held), anything else renamed from its .part."""
    saved, skipped, replaced, badname = [], [], [], []
    if ext == ".zip" and not single:
        import zipfile
        try:
            with zipfile.ZipFile(tmp) as z:
                for info in z.infolist():
                    base = os.path.basename(info.filename)
                    if info.is_dir() or not base or "__MACOSX" in info.filename or base.startswith("."):
                        continue
                    if os.path.splitext(base)[1].lower() not in UPLOAD_EXTS - {".zip"}:
                        skipped.append(base)
                        continue
                    try:
                        base = _upload_name(_tidy_upload_name(base), "File name")
                    except ValueError:
                        badname.append(base)
                        continue
                    # a detail crop goes back in its folder (fizgig_detail_crops/<size>/): it shares its picture's name
                    parts, into, key = info.filename.replace("\\", "/").split("/"), dest, base
                    if len(parts) >= 3 and parts[-3] == "fizgig_detail_crops" and re.fullmatch(r"\d+(\.\d+)?mp",
                                                                                               parts[-2]):
                        into, key = os.path.join(dest, parts[-3], parts[-2]), "/".join(parts[-3:-1] + [base])
                        os.makedirs(into, exist_ok=True)
                    elif len(parts) >= 2 and parts[-2] == "detail_masters":   # Train on the crops only: the pictures kept
                        into, key = os.path.join(dest, "detail_masters"), "detail_masters/" + base
                        os.makedirs(into, exist_ok=True)
                    if key in saved or os.path.exists(os.path.join(into, base)):
                        replaced.append(key)
                    with z.open(info) as src, open(os.path.join(into, base), "wb") as out:
                        while chunk := src.read(1 << 20):
                            out.write(chunk)
                    saved.append(key)
        except zipfile.BadZipFile:
            raise ValueError(f"{name}: not a readable zip.")
        finally:
            os.remove(tmp)
    else:
        if os.path.exists(os.path.join(dest, name)):
            replaced.append(name)
        os.replace(tmp, os.path.join(dest, name))
        saved.append(name)
    return {"folder": _upload_top(dest, single), "saved": sorted(set(saved)), "skipped": skipped,
            "replaced": replaced,
            "badname": badname}


# ---- model downloads: the desktop's "Download models for me" (fizgig.scripts.fetch_models) ----------------------
_fetch = {"proc": None, "state": "idle", "family": "", "file": "", "done": 0, "total": 0, "lines": [],
          "then_start": None}           # (family, values, image folder): Start pressed before the model was here


def _only_downloads(desc, problems):
    """True when everything stopping a Start is this model's files not downloaded yet, all of which Download models
    for me fetches."""
    labels = [f.label for f in desc.model_files if f.repo and f.path and f.bulk_fetch]
    return bool(problems) and all(any(p.startswith((f"{lab} path is empty", f"{lab} file does not exist"))
                                      for lab in labels) for p in problems)


def _fetch_then_start(desc, family, values, image_folder, problems):
    """Start pressed on a model not downloaded yet: Download models for me for it, and the run starts once it's done
    (the server does both, so it happens with the page closed too)."""
    with _lock:
        going = _run["proc"] is not None and _run["proc"].poll() is None or _run["state"] in ("starting", "running")
    if going:
        return {"error": "A run is already going. Stop or pause it first."}
    if any(f.gated and f.repo and f.bulk_fetch for f in desc.model_files) and not os.environ.get("HF_TOKEN", "").strip():
        return {"problems": problems + [f"{desc.display_name}'s files need a Hugging Face token: download them on the "
                                        "Preferences tab (its Download models for me, with the token box there)."]}
    try:
        _start_fetch(desc.key)
    except ValueError as e:
        return {"problems": problems + [str(e)]}
    with _lock:
        _fetch["then_start"] = (family, values, image_folder)
    append_log(f"{desc.display_name}'s model files aren't here yet: downloading them, then the run starts.\n")
    return {"fetching": True, "family": desc.key}


def _fetch_status() -> dict:
    with _lock:
        out = {k: v for k, v in _fetch.items() if k not in ("proc", "lines", "then_start")}
        out["then_start"] = bool(_fetch["then_start"])
        out["lines"] = _fetch["lines"][-40:]
    out["env_token"] = bool(os.environ.get("HF_TOKEN"))
    return out


def _start_fetch(family, token="", optional=False, choices=None, *, refined=False):
    """The family's model files plus the helper models, into <repo>/models (a pod links that to its volume), paths
    written to Preferences by the fetcher. A token is passed to that one download only, never written to disk."""
    desc = _files_family(family)
    family = desc.key if desc is not None else family
    if desc is None:
        raise ValueError(f"Unknown family: {family}")
    token = (token or "").strip() or os.environ.get("HF_TOKEN", "").strip()
    if refined and family != "krea2":
        raise ValueError("Refined INT4 is only available for Krea 2.")
    if not refined and any(f.gated and f.repo and f.bulk_fetch for f in desc.model_files) and not token:
        raise ValueError(f"{desc.display_name}'s files need a Hugging Face token.")
    with _lock:
        if _fetch["proc"] is not None and _fetch["proc"].poll() is None:
            raise ValueError("A model download is already running.")
    cmd = [sys.executable, "-m", "fizgig.scripts.fetch_models", "--progress"]
    if refined:
        cmd += ["--refined-int4", "--models-dir", user_data.MODELS_DIR]
    else:
        cmd += ["--family", "tools", "--family", family]
        if optional or not desc.fetch_optional_label:
            cmd.append("--include-optional")
    offered = {f.pref_key for f in desc.model_files if f.fetch_choice}
    for key, pick in ({} if refined else (choices or {})).items():   # the card's pick for a file offered with another build
        if key in offered and pick in ("main", "alt"):
            cmd += ["--choose", f"{key}={pick}"]
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONPATH=os.path.join(BASE_DIR, "src"))
    if token:
        env["HF_TOKEN"] = token
    kw = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            encoding="utf-8", errors="replace", env=env, cwd=BASE_DIR, **kw)
    with _lock:
        _fetch.update(proc=proc, state="running", family=family, refined=refined, file="", done=0, total=0, lines=[], then_start=None,
                      rate=0.0, eta=None, said=-1)
    threading.Thread(target=_fetch_watch, args=(proc,), daemon=True).start()


_on_use = {}          # pref key -> {"state": "running" | "failed" | "done", "at": time}: files fetched on first use


def _fetch_on_use(f):
    """One model file declared fetch_on_use, downloaded the first time its feature is used: into the models folder
    on a worker thread, its Preferences row set once it is complete (hf_hub_download writes the final name only
    then). A failed download is tried again 30 s on, not on every form change. Returns "running" / "failed" / ""."""
    with _lock:
        st = _on_use.get(f.pref_key)
        if st and (st["state"] == "running" or (st["state"] == "failed" and time.time() - st["at"] < 30)):
            return st["state"]
        _on_use[f.pref_key] = {"state": "running", "at": time.time()}

    def work():
        try:
            from fizgig.utils import hf_public
            got = hf_public.download(repo_id=f.repo, filename=f.path, local_dir=user_data.MODELS_DIR)
            dest = os.path.join(user_data.MODELS_DIR, f.local_name or os.path.basename(f.path))
            if os.path.normcase(os.path.abspath(got)) != os.path.normcase(os.path.abspath(dest)):
                os.replace(got, dest)             # a file in a repo subfolder: to the models folder itself
            update_prefs({f.pref_key: dest})
            with _lock:
                _on_use[f.pref_key] = {"state": "done", "at": time.time()}
            logger.info(f"Downloaded {os.path.basename(dest)} on first use")
        except Exception as e:
            with _lock:
                _on_use[f.pref_key] = {"state": "failed", "at": time.time()}
            logger.warning(f"Couldn't download {f.path} from {f.repo}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return "running"


def _on_use_gb(f):
    """How much of a first-use download has arrived, in GB: hf_hub_download's part file in the models folder's
    .cache (a hashed name ending .incomplete) until it is complete - the largest there, as a resumed one may sit
    beside an older leftover."""
    d = os.path.join(user_data.MODELS_DIR, ".cache", "huggingface", "download", os.path.dirname(f.path))
    try:
        return max((os.path.getsize(os.path.join(d, n)) for n in os.listdir(d) if n.endswith(".incomplete")),
                   default=0) / 2 ** 30
    except OSError:
        return 0.0


def _look_fetch(desc, values, path):
    """The preview look LoRA (MOSS-Image's SFT look LoRA), ticked on the Samples tab: its own download
    (_fetch_on_use) when it is not on disk. Returns (state, GB arrived of GB): state "running" / "failed" / "done"
    (just finished: the note says so) / "" (nothing to say)."""
    look = desc.preview_look()
    if look is None or not look.fetch_on_use or not values.get("FAMILY_PREVIEW_LOOK"):
        return "", None
    if path and os.path.isfile(path):
        with _lock:
            st = _on_use.get(look.pref_key) or {}
        return ("done" if st.get("state") == "done" and time.time() - st["at"] < 120 else ""), None
    state = _fetch_on_use(look)
    return state, ((_on_use_gb(look), look.size_gb) if state == "running" else None)


def _fmt_left(s):
    s = int(max(0, s))
    return f"about {s // 3600} h {s % 3600 // 60} min" if s >= 3600 else \
        f"about {max(1, round(s / 60))} min" if s >= 90 else f"about {max(1, s)} s"


def _fetch_progress(done, total, file, now):
    """A [progress] line: the file's bytes, its speed (bytes/s since it started) and time left, and - while Start
    waits on it (#327) - a line in the run's log as each file starts and at every tenth, so the log says what's
    happening too. Under _lock, so it returns those lines for the caller to log once the lock is let go."""
    say = []
    if file != _fetch.get("file") or done < _fetch.get("done", 0):          # a new file
        _fetch.update(file_t0=now, file_d0=done, rate=0.0, eta=None, said=-1)
        if _fetch["then_start"] and total:
            say.append(f"Downloading {file} ({total / 1024 ** 3:.1f} GB)…\n")
    _fetch.update(done=done, total=total, file=file)
    took = now - _fetch.get("file_t0", now)
    if took >= 3 and done > _fetch.get("file_d0", 0):
        rate = (done - _fetch["file_d0"]) / took
        _fetch.update(rate=rate, eta=(total - done) / rate if total else None)
    tenth = int(10 * done / total) if total else -1
    if _fetch["then_start"] and total and 0 < tenth < 10 and tenth > _fetch.get("said", -1):
        _fetch["said"] = tenth
        speed = f", {_fetch['rate'] / 1024 ** 2:.0f} MB/s, {_fmt_left(_fetch['eta'])} left" \
            if _fetch.get("rate") and _fetch.get("eta") is not None else ""
        say.append(f"  {file}: {done / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GB ({10 * tenth}%){speed}\n")
    return say


def _fetch_watch(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        m = re.match(r"\s*\[progress\] (\d+) (\d+) (.+)$", line)
        say = []
        with _lock:
            if m:
                say = _fetch_progress(int(m.group(1)), int(m.group(2)), m.group(3), time.time())
            else:
                _fetch["lines"].append(line)
                del _fetch["lines"][:-200]
        for text in say:                  # the run's log (append_log takes _lock itself)
            append_log(text)
    code = proc.wait()
    with _lock:
        if _fetch["state"] == "running":
            _fetch["state"] = "done" if code == 0 else "failed"
        then, _fetch["then_start"] = _fetch["then_start"], None
        ok = _fetch["state"] == "done"
    if then and ok:                       # Start was pressed before the model was here: the run starts now
        r = _start(*then)
        if not r.get("ok"):
            append_log("The download finished but the run didn't start: "
                       + "; ".join(r.get("problems") or [r.get("error") or "?"]) + "\n")
    elif then:
        append_log("The model download didn't finish, so the run didn't start: see Preferences, where pressing "
                   "Download models for me again carries on.\n")


def captioner_for(prefs) -> str:
    """The captioner (the Captions tab's Qwen3-VL and auto-recaption): the secondary captioning model when that row is
    set to a file it can read (#270), else the Krea 2 text encoder."""
    sec = pref_path(prefs, captions.SECONDARY_PREF)
    if sec and os.path.isfile(sec) and not captions.captioner_problem(sec):
        return sec
    return pref_path(prefs, "krea2_text_encoder")


def secondary_captioner_note(prefs) -> str:
    """The secondary captioning row's line for Preferences: what captions, or why the file set there can't."""
    sec = pref_path(prefs, captions.SECONDARY_PREF)
    if not sec:
        return ""
    if not os.path.isfile(sec):
        return "That file isn't there: captioning uses the Krea 2 text encoder."
    why = captions.captioner_problem(sec)
    return (f"Not used - {why}. Captioning uses the Krea 2 text encoder." if why
            else f"Captioning (the Captions tab and auto-recaption) uses {os.path.basename(sec)}.")


def _caption_gpu_check(need_gb):
    """With a run training, a caption job only starts when the card has room for it beside the run (what the job
    needs + 3 GB)."""
    with _lock:
        mine = _run["proc"] is not None and _run["proc"].poll() is None
    if not mine:
        return
    g = _chosen_gpu(list_gpus(), os.environ.get("CUDA_VISIBLE_DEVICES") or load_prefs().get("cuda_device"))
    if g is None:
        free = 0.0
        # ROCm launch only (#188). NVIDIA path keeps free=0 when list_gpus is empty (same as before).
        if _rocm_launch():
            try:
                from fizgig.utils.vram_monitor import read_amd_gpu_vram
                hit = read_amd_gpu_vram()
                if hit and hit[1] > 0:
                    free = (hit[1] - hit[0]) / 2 ** 30
            except Exception:
                pass
    else:
        free = g["total_gb"] - g["used_gb"]
        # ROCm synthetic row (uuid ""): typeperf may still report used=0 before its first sample - refuse
        # captioning beside a run until a real used reading exists.
        if _rocm_launch() and g.get("uuid") == "" and g["used_gb"] <= 0 and free >= need_gb + 3.0:
            try:
                from fizgig.utils.vram_monitor import read_amd_gpu_vram
                hit = read_amd_gpu_vram()
                if hit is None or hit[0] <= 0:
                    free = 0.0
                else:
                    free = (hit[1] - hit[0]) / 2 ** 30
            except Exception:
                free = 0.0
    if free < need_gb + 3.0:
        raise ValueError(f"A run is training and the card has {free:.0f} GB free; this needs about {need_gb + 3:.0f} GB "
                         f"beside it. Wait for the run to finish, or pause it.")


def _caption_args(b):
    prefs = load_prefs()
    desc = _files_family(b.get("family", ""))
    media = set(desc.media) if desc is not None else {"photo"}
    folder = str(b.get("folder") or "")
    if not os.path.isdir(folder):
        raise ValueError("Choose the training folder on the Start tab first.")
    return prefs, folder, "clip" in media, "photo" in media, "voice" in media


def _cancel_fetch():
    """Partial files resume next time; Preferences are only written when a file is complete."""
    with _lock:
        proc = _fetch["proc"]
        if proc is None or proc.poll() is not None:
            return False
        _fetch["state"] = "cancelled"
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, **_NO_WINDOW)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            proc.terminate()
    return True


# ---- the HTTP side ----------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    password: str | None = None
    local_only = True

    def log_message(self, fmt, *args):            # quiet: the console is for the run
        pass

    # -- replies
    def _send(self, code, body: bytes, ctype, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code=200, extra=()):
        self._send(code, json.dumps(data, default=str).encode("utf-8"), "application/json; charset=utf-8", extra)

    def _file(self, path, ctype=None):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return self.json({"error": "not found"}, 404)
        self._send(200, data, ctype or mimetypes.guess_type(path)[0] or "application/octet-stream")

    def _stream(self, path, attachment=True, filename=None, keep=False):
        """A file sent in pieces (a fine-tune checkpoint is ~10 GB; it never sits in memory), honouring a byte
        range: a player dragged along a song or clip asks for "Range: bytes=N-" and gets just that (206), and a
        dropped download can carry on where it stopped. attachment: a download (else played in the page). keep: the
        address names this exact file (a render's gen, a file's modified time), so the browser may keep it - a clip
        played, looped or played again is not fetched again."""
        try:
            size = os.path.getsize(path)
            f = open(path, "rb")
        except OSError:
            return self.json({"error": "not found"}, 404)
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:                                         # "bytes=-N": the last N bytes
                start = max(0, size - int(m.group(2)))
            if start >= size or start > end:
                f.close()
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return None
            code = 206
        name = (filename or os.path.basename(path)).replace('"', "")
        with f:
            f.seek(start)
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream" if attachment
                             else mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Cache-Control", "private, max-age=86400" if keep and not attachment else "no-store")
            self.end_headers()
            left = end - start + 1
            try:
                while left > 0 and (chunk := f.read(min(left, 8 << 20))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    # -- access
    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        return not self.local_only or host in LOCAL_HOSTS

    def _session(self):
        return hmac.new(_session_key().encode(), (self.password or "").encode(), hashlib.sha256).hexdigest()

    def _cookie(self, remember=False):
        """The login cookie: for 30 days on this device with Keep me logged in, else until the browser closes.
        Secure through a RunPod pod's HTTPS proxy (a Vast.ai instance's ports are plain http: a Secure cookie would
        never be kept there)."""
        return ("Set-Cookie", f"fizgig_session={self._session()}; Path=/; HttpOnly; SameSite=Strict"
                              + ("; Max-Age=2592000" if remember else "") + ("; Secure" if on_runpod() else ""))

    def _logged_in(self):
        if not self.password:
            return True
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "fizgig_session" and hmac.compare_digest(v, self._session()):
                return True
        return False

    def _api_ok(self, qs=None):
        token = self.headers.get("X-Fizgig-Token") or ((qs or {}).get("t") or [""])[0]
        if not hmac.compare_digest(token, TOKEN):
            self.json({"error": "Reload the page."}, 403)
            return False
        if not self._logged_in():
            self.json({"error": "Log in first.", "login": True}, 401)
            return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return {}

    def _await_startup(self):
        """Static assets may arrive early, but backend requests must see restored state."""
        done = getattr(getattr(self, "server", None), "startup_done", None)
        if done is None:
            return True
        if done.wait(60) and self.server.startup_ok:
            return True
        self.json({"error": "Fizgig's backend did not finish starting. Restart Fizgig or check its startup log."}, 503)
        return False

    # -- GET
    def _get(self):
        if not self._host_ok():
            return self.json({"error": "bad host"}, 403)
        u = urlparse(self.path)
        path, qs = u.path, parse_qs(u.query)
        if path.startswith("/api/") and not self._await_startup():
            return
        if path.startswith("/api/") and not path.startswith("/api/app/"):
            _page_seen[0] = time.time()          # a page is open (it asks for /api/run every 2 s)
        if path in ("/", "/index.html"):
            with open(os.path.join(STATIC_DIR, "index.html"), encoding="utf-8") as f:
                page = f.read().replace("__FIZGIG_TOKEN__", TOKEN)
            # the Fizgig app window (fizgig/web/app_window.py) started this server: its one key logs it in, so the
            # web password guards the network, not the window on this computer
            key = os.environ.get("FIZGIG_APP_KEY", "")
            extra = ([self._cookie()]
                     if key and self.password and hmac.compare_digest((qs.get("app_key") or [""])[0], key) else [])
            phone = (qs.get("phone") or [""])[0]
            if phone and self.password and _phone_pass_take(phone):
                extra = [self._cookie(remember=True)]
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8", extra=extra)
        if path == "/welcome.mp4":                  # the welcome popup's tour (it ships with Fizgig: no network)
            return self._stream(os.path.join(STATIC_DIR, "welcome_v8.mp4"), attachment=False)  # ranged: it seeks
        if path in ("/app.js", "/progressive.js", "/sample_blur.js", "/stream_prefs.js", "/push_notifications.js", "/caption_studio_tags.js", "/caption_studio_viz.js",
                    "/caption_studio_learning.js",
                    "/caption_studio_selection.js", "/caption_studio_training_picks.js",
                    "/caption_theme.js", "/caption_image_perf.js", "/caption_thumb_rail.js", "/caption_remove_bridge.js", "/mask_stroke_worker.js",
                    "/caption_studio_graph_worker.js", "/caption_studio_index_worker.js",
                    "/style.css", "/caption_tagbench_theme.css", "/qrcode.js", "/startup-pigeon.js", "/startup-pigeon.css"):
            return self._file(os.path.join(STATIC_DIR, path[1:]),
                              "application/javascript; charset=utf-8" if path.endswith(".js") else "text/css")
        if path == "/pigeon-frames.json":
            return self._file(os.path.join(STATIC_DIR, "pigeon-frames.json"), "application/json")
        if path == "/icon.png":
            return self._file(os.path.join(STATIC_DIR, "icon.png"))
        if path == "/logo.jpg":
            return self._file(os.path.join(BASE_DIR, "docs", "assets", "logo.jpg"))
        if path in ("/manifest.webmanifest", "/icon-192.png", "/icon-512.png"):   # Add to Home Screen (no login:
            return self._file(os.path.join(STATIC_DIR, path[1:]),                 # a phone fetches it without one)
                              "application/manifest+json" if path.endswith(".webmanifest") else None)
        if not path.startswith("/api/") or not self._api_ok(qs):
            return None if path.startswith("/api/") else self.json({"error": "not found"}, 404)

        if path == "/api/notifications":
            return self.json(push_notifications.status())
        if path == "/api/schema":
            response = self.json({**initial_schema(ref_dit_set=bool(pref_path(load_prefs(), "minimax_ref_dit"))),
                                  "logged_in": True, "outdated": _code_stamp() > _STARTED_CODE + 1})
            if startup_profile.enabled():
                startup_profile.flush_async()
            return response
        if path == "/api/pod/files_login":          # the sidebar pill: the file manager's login, for whoever is in
            from fizgig.web import pod_stop
            fm, pw = pod_stop.file_manager(), self.password or ""
            if not fm or fm["login"] == "none" or not pw:
                return self.json({"user": "admin", "password": None, "login": (fm or {}).get("login")})
            return self.json({"user": "admin", "login": fm["login"],
                              "password": pw.ljust(12, "0") if fm["login"] == "padded" else pw})
        if path == "/api/prefs":
            from fizgig.web import pod_stop
            p = load_prefs()
            began = time.monotonic()
            gpus = list_gpus()
            startup_profile.mark("server.preferences-gpu-probe", duration_ms=(time.monotonic()-began)*1000)
            if startup_profile.enabled():
                startup_profile.flush_async()
            return self.json({"models": {k: str(p.get(k) or "") for d in training_families()
                                         for k in form.model_keys(d)},
                              "cache_dir": str(p.get("cache_dir") or ""),
                              "settings": {k: str(p.get(k) or "") for k in SETTING_PREFS},
                              "sageattention_option": sageattention_option(),
                              "captioning": {"main": pref_path(p, "krea2_text_encoder"),
                                             "main_ok": bool(pref_path(p, "krea2_text_encoder")
                                                             and os.path.isfile(pref_path(p, "krea2_text_encoder"))),
                                             "others": captions.other_captioners()},
                              "captioner": {"path": str(p.get(captions.SECONDARY_PREF) or ""),
                                            "note": secondary_captioner_note(p),
                                            "links": [{"label": lab, "href": f"https://huggingface.co/{r}/blob/main/{f}"}
                                                      for lab, r, f in captions.SECONDARY_LINKS]},
                              "abs": {k: pref_path(p, k) for k in ("profiles_dir", "cache_dir")},
                              "lora_output_dir": str(p.get("lora_output_dir") or ""), "output_default": default_output_dir(),
                              "web_port": saved_port(p), "port_now": self.server.server_address[1], "on_pod": on_pod(), "file_manager": pod_stop.file_manager(), "host_name": socket.gethostname(), "port_fixed": getattr(self, "port_fixed", False),
                              "password_on": bool(self.password),
                              "password_saved": bool(str(p.get("web_password") or "").strip()),
                              "welcome_hidden": str(p.get("welcome_v8_hidden") or "") == "1",
                              # the launch tip to turn off CUDA Sysmem Fallback: Windows with an NVIDIA card (nvidia-smi
                              # answers), until Don't show this again
                              "sysmem_tip": sys.platform == "win32" and str(p.get("sysmem_tip_hidden") or "") != "1"
                              and _has_nvidia(gpus),
                              "qt_disable_gpu": __import__("fizgig.web.webview2_performance", fromlist=["gpu_disabled"]).gpu_disabled(p),
                              # the app window's GPU switch: Linux's (Qt WebEngine) and Windows' (WebView2) windows
                              "qt_gpu_option": sys.platform.startswith("linux") or sys.platform == "win32",
                              "launch_mode": p.get("launch_mode") if p.get("launch_mode") in ("desktop", "browser", "headless") else "desktop",
                              "password_env": bool(os.environ.get("FIZGIG_PASSWORD")) or getattr(self, "password_arg", False),
                              "lan_ip": __import__("fizgig.web.port", fromlist=["x"]).lan_ip(),
                              "cuda_device": str(p.get("cuda_device") or ""), "gpus": gpus,
                              "pod": {"stop_when_done": str(p.get("runpod_stop_when_done") or "0") == "1",
                                      "key_saved": bool(str(p.get("runpod_api_key") or "").strip()),
                                      "key_env": bool((os.environ.get("RUNPOD_STOP_API_KEY") or "").strip()),
                                      "pod_id": __import__("fizgig.web.pod_stop", fromlist=["x"]).pod_id(),
                                      "storage": pod_storage(), "provider": "vast" if on_vast() and not on_runpod()
                                      else "runpod", "https": __import__("fizgig.web.pod_stop",
                                                                         fromlist=["x"]).tunnels().get("web", "")}
                              if on_runpod() or on_vast() else None,     # the rented GPU's own card
                              "gpu_env_locked": bool(os.environ.get("CUDA_VISIBLE_DEVICES"))})
        if path == "/api/state":
            st = load_state()
            for fam_key, vals in (st.get("values") or {}).items():   # an older save's "Default" -> "Model default"
                vals = _draft_values(vals)
                form.migrate_values(get_family(fam_key), vals)
                st["values"][fam_key] = vals
            shared = load_last_used().get("image_folder")
            if shared:                               # the desktop's choice, if it made one since
                st["image_folder"] = shared
            return self.json(st)
        if path == "/api/trigger":                   # the training folder's trigger word
            return self.json({"word": folder_trigger((qs.get("folder") or [""])[0])})
        if path == "/api/fetch":
            return self.json(_fetch_status())
        if path.startswith(("/api/helper/", "/api/helpers")):   # helpers: another Fizgig's GPU (web/helpers.py)
            from fizgig.web import helpers
            g = lambda k: (qs.get(k) or [""])[0]
            try:
                if path == "/api/helpers":
                    helpers.ensure_lead()
                    return self.json(helpers.listing(look=g("look") == "1"))
                if path == "/api/helper/info":
                    return self.json(helpers.info())
                if path == "/api/helper/checkpoint_sha":   # a computer that brought a checkpoint home checks it
                    return self.json(helpers.checkpoint_sha(g("path")))
                if path == "/api/helpers/remote_status":
                    return self.json(helpers.remote_status())
                if path == "/api/helper/move_file":       # a run moved here: a file of it, for the computer it came from
                    return self._send(200, helpers.move_piece(g("tag"), g("name"), int(g("offset") or 0),
                                                              int(g("n") or helpers.PIECE)), "application/octet-stream")
                if path == "/api/helpers/share_cache":     # the run's cache, a piece at a time, for a helper pulling
                    return self._send(200, helpers.share_cache_piece(g("i") or 0, g("name"), int(g("offset") or 0),
                                                                     int(g("n") or helpers.PIECE)), "application/octet-stream")
                if path == "/api/helpers/share_startfile":
                    return self._send(200, helpers.share_start_piece(g("epoch"), int(g("offset") or 0),
                                                                     int(g("n") or helpers.PIECE)), "application/octet-stream")
                if path == "/api/helper/share_state":
                    return self.json(helpers.share_state(g("tag"), int(g("epoch") or 0)))
                if path == "/api/helper/share_file":
                    return self._file(helpers.share_file(g("tag"), int(g("epoch") or 0)))
                if path == "/api/helper/have":
                    return self.json(helpers.have(g("name")))
                if path == "/api/helper/speed":          # a link test's download: bytes to time
                    return self._send(200, helpers.speed_piece(int(g("n") or helpers.PIECE)), "application/octet-stream")
                if path == "/api/helper/status":
                    return self.json(helpers.status(g("job")))
                if path == "/api/helper/file":
                    return self._file(helpers.file_path(g("job"), g("name")))
                if path == "/api/helpers/lora":          # a round's LoRA, a piece at a time, for a helper pulling it
                    return self._send(200, helpers.lora_file(g("round"), int(g("offset") or 0),
                                                             int(g("n") or helpers.PIECE), g("which") or "lora"),
                                      "application/octet-stream")
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/captioners/status":          # Preferences' Other captioning models, while one downloads
            return self.json({"others": captions.other_captioners()})
        if path == "/api/captions/options":
            p = load_prefs()
            cap = captioner_for(p)
            sec = pref_path(p, captions.SECONDARY_PREF)
            desc = get_family((qs.get("family") or [""])[0])
            return self.json({**captions.options(p, cap if cap and os.path.isfile(cap) else "",
                                                 cap if cap and cap == sec else ""),
                              "clips": "clip" in getattr(desc, "media", ()),
                              "song_words": getattr(desc, "song_captions", "") if desc is not None else ""})
        if path == "/api/presets":               # a model's presets: the built-in ones, then the ones you saved
            desc = _preset_family((qs.get("family") or [""])[0])
            if desc is None:
                return self.json({"error": "unknown family"}, 400)
            built = [n for n, _ in (desc.presets or ())]
            return self.json({"builtin": built, "user": [n for n in user_presets(desc) if n not in built]})
        if path == "/api/prompt_sets":           # the Samples tab's saved prompt sets
            return self.json({"sets": prompt_sets()})
        if path == "/api/runs/next_name":           # the next free name for another run of the same thing (name_2)
            return self.json({"name": next_run_name((qs.get("name") or [""])[0], (qs.get("dir") or [""])[0])})
        if path == "/api/studio/families":
            return self.json({"families": [{"key": d.key, "name": d.display_name} for d in studio.families()]})
        if path == "/api/studio/layout":
            try:
                desc = _studio_desc((qs.get("family") or [""])[0])
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
            return self.json(studio.layout(desc, load_prefs(), pref_path, samples=_studio_samples(desc)))
        if path == "/api/studio/checkpoint_mix/status":
            from fizgig.web import checkpoint_mixer
            return self.json(checkpoint_mixer.status())
        if path == "/api/studio/status":
            return self.json(studio.status())
        if path == "/api/refmod/info":              # RefMod Toolkit: its choices, the desktop's last setup, presets
            from fizgig.web import refmod_studio as rms
            fams = rms.families()
            want = (qs.get("family") or [""])[0]
            desc = next((d for d in fams if d.key == want), fams[0] if fams else None)
            return self.json(rms.info(desc, _read_json(LAST_USED_FILE)))
        if path == "/api/refmod/scan":
            from fizgig.web import refmod_studio as rms
            return self.json(rms.scan((qs.get("folder") or [""])[0].strip(), (qs.get("lora") or [""])[0].strip()))
        if path == "/api/refmod/graphs":            # the pack's graph presets in <mods folder>/graph_presets
            from fizgig.web import refmod_studio as rms
            return self.json({"presets": rms.graph_presets((qs.get("folder") or [""])[0].strip())})
        if path == "/api/refmod/status":
            return self.json(studio.refmod_status())
        if path == "/api/refmod/media":             # a render: its PNG, or (mp4=1) its clip
            it = studio.refmod_item((qs.get("gen") or ["0"])[0], (qs.get("side") or [""])[0], (qs.get("i") or ["0"])[0])
            p = (it or {}).get("mp4" if (qs.get("mp4") or [""])[0] else "png") or ""
            if not p or not os.path.isfile(p):
                return self.json({"error": "no picture"}, 404)
            return self._stream(p, attachment=False)
        if path == "/api/studio/image":
            p = studio.image((qs.get("which") or [""])[0], (qs.get("gen") or [""])[0])
            if not p:
                return self.json({"error": "no picture yet"}, 404)
            dl = re.sub(r'[\\/:*?"<>|]+', "_", (qs.get("dl") or [""])[0])        # a Save / Download button
            if dl:                                    # the name the page asks for, with the file's own extension
                dl = os.path.splitext(dl)[0] + os.path.splitext(p)[1]
            if dl and (qs.get("which") or [""])[0] in ("baseline", "tweaked"):
                # Use the metadata pinned when the render started, not a later slider edit.
                setup = studio.render_setup_for((qs.get("gen") or [""])[0])
                if not setup and (qs.get("which") or [""])[0] == "tweaked" and _STUDIO_DL_SETUP:
                    setup = _STUDIO_DL_SETUP[0]  # compatibility with older clients
                png = studio.png_with_setup(p, setup) if setup else None
                if png is not None:
                    return self._send(200, png, "image/png",
                                      [("Content-Disposition", f'attachment; filename="{dl}"')])
            return self._stream(p, attachment=bool(dl), filename=dl or None, keep=bool((qs.get("gen") or [""])[0]))
        if path == "/api/studio/peaks":             # a song's waveform for the player's strip
            p = studio.image((qs.get("which") or [""])[0], (qs.get("gen") or [""])[0])
            if not p or not p.lower().endswith(".wav"):
                return self.json({"error": "no song"}, 404)
            return self.json(studio.song_peaks(p))
        if path == "/api/extract/info":             # Extract: the models, a model's presets and block picker
            from fizgig.web import tools
            fams = tools.families()
            want = (qs.get("family") or [""])[0]
            desc = next((d for d in fams if d.key == want), fams[0] if fams else None)
            if desc is None:
                return self.json({"error": "No model offers Extract."}, 404)
            out_dir = str(((load_state().get("values") or {}).get(desc.key) or {}).get("LORA_OUTPUT_DIR") or "").strip()
            return self.json({"families": [{"key": d.key, "name": d.display_name} for d in fams],
                              **tools.info(desc, out_dir or default_output_dir())})
        if path == "/api/extract/status":
            from fizgig.web import tools
            return self.json(tools.status("extract"))
        if path == "/api/royale/info":              # LoRA Royale: the models that offer it, and what each takes
            from fizgig.web import royale
            fams = royale.families()
            want = (qs.get("family") or [""])[0]
            d = next((x for x in fams if x.key == want), fams[0] if fams else None)
            out_dir = str(((load_state().get("values") or {}).get(d.key) or {}).get("LORA_OUTPUT_DIR") or "").strip()                 if d is not None else ""
            return self.json({"families": [{"key": x.key, "name": x.display_name, "video": bool(x.video_workbench)}
                                           for x in fams], "family": d.key if d else "",
                              "reference_kind": (d.reference_kind or "") if d else "",
                              "reference_strength": bool(d and d.reference_strength),
                              "out_dir": out_dir or default_output_dir()})
        if path == "/api/royale/scan":
            from fizgig.web import royale
            return self.json(royale.scan((qs.get("folder") or [""])[0]))
        if path == "/api/royale/status":
            return self.json(studio.royale_status())
        if path == "/api/royale/travel/status":
            return self.json(studio.travel_status())
        if path == "/api/royale/travel/image":      # a travel frame, or the comparison sheet (no i)
            i = (qs.get("i") or [None])[0]
            p = studio.travel_file((qs.get("mode") or [""])[0], None if i in (None, "") else int(i))
            if not p:
                return self.json({"error": "no picture"}, 404)
            return self._stream(p, attachment=False)
        if path == "/api/royale/pt":                # prompt travel: its presets, subjects and a travel's waypoints
            from fizgig.lora_royale import SEED_TRAVEL_PRESETS
            from fizgig.lora_royale import prompt_travel as pt
            dim, subj = (qs.get("dim") or [""])[0], (qs.get("subject") or ["Woman"])[0]
            preset = pt.PRESETS_BY_NAME.get((qs.get("preset") or [""])[0])
            words = (pt.parse_custom((qs.get("custom") or [""])[0]) if dim == "Custom" else
                     pt.waypoints_for(dim, subj) if dim else [])
            return self.json({"presets": pt.PRESET_NAMES, "subjects": pt.SUBJECT_LABELS, "words": words,
                              "seed_presets": SEED_TRAVEL_PRESETS,
                              "preset": dict(preset, prompt=pt.fill_subject(preset["prompt"], subj)) if preset else None})
        if path == "/api/royale/image":             # one render (by its place in the run)
            p = studio.royale_png((qs.get("i") or ["-1"])[0])
            if not p:
                return self.json({"error": "no picture"}, 404)
            return self._stream(p, attachment=False)
        if path == "/api/studio/render_choice":     # the workbench's render choice, and Studio's note with it
            desc = get_family((qs.get("family") or [""])[0])
            if desc is None:
                return self.json({"render_choice": None})
            sm = _studio_samples(desc) if desc.workbench_follows_samples else None
            L = studio.layout(desc, load_prefs(), pref_path, samples=sm)
            return self.json({k: L.get(k) for k in ("key", "render_choice", "follow_ck", "follow_look", "follow_turbo",
                                                     "follow_steps", "follow_cfg", "follows_samples")})
        if path == "/api/profile/info":             # Profiler: the models that offer it
            from fizgig.web import tools
            return self.json({"families": [{"key": d.key, "name": d.display_name} for d in tools.families("profiler")]})
        if path == "/api/profile/prefill":          # prompts from the LoRA's trigger, its run's subject photos
            from fizgig.web import tools
            p = (qs.get("path") or [""])[0]
            return self.json(tools.profile_prefill(p) if os.path.isfile(p) else {})
        if path == "/api/profile/status":
            from fizgig.web import tools
            return self.json(tools.status("profile"))
        if path == "/api/profile/report":           # a Profiler report (the profiles folder's HTML)
            p = (qs.get("path") or [""])[0]
            root = os.path.abspath(pref_path(load_prefs(), "profiles_dir") or user_file("profiles"))
            if not p.lower().endswith(".html") or not os.path.isfile(p) or                     os.path.commonpath([root, os.path.abspath(p)]) != root:
                return self.json({"error": "not a report"}, 404)
            with open(p, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/metadata":                  # Metadata: any .safetensors file's metadata (header only)
            p = (qs.get("path") or [""])[0]
            if not p.lower().endswith(".safetensors") or not os.path.isfile(p):
                return self.json({"error": "Choose a .safetensors file (that file isn't there)."}, 404)
            from fizgig.utils.st_meta import read_metadata
            try:
                return self.json({"meta": read_metadata(p), "size": os.path.getsize(p)})
            except (OSError, ValueError) as e:
                return self.json({"error": f"Could not read metadata: {e}"}, 400)
        if path == "/api/studio/setups":
            return self.json({"setups": _setups()})
        if path == "/api/studio/setup":
            try:
                d = user_data.read_json(_setup_path((qs.get("name") or [""])[0]))
            except (OSError, ValueError) as e:
                return self.json({"error": f"Could not read the setup: {e}"}, 404)
            if not isinstance(d, dict) or not d.get("fizgig_repair_setup"):
                return self.json({"error": "That file isn't a Studio setup."}, 404)
            return self.json(d)
        if path == "/api/studio/map":                # the maps over the Tweaked render, once made
            return self.json(studio.map_status())
        if path == "/api/studio/metrics":            # the pair on screen, measured (and likeness to a reference)
            return self.json(studio.metrics((qs.get("ref") or [""])[0]))
        if path == "/api/studio/epochs":             # the run a LoRA belongs to (the mix's Up to dial)
            p = (qs.get("path") or [""])[0]
            if not p.lower().endswith(".safetensors") or not os.path.isfile(p):
                return self.json({"error": "That LoRA isn't there."}, 404)
            from fizgig.families.epochs import run_epochs
            run = run_epochs(p)
            own = next((e for e, f in run if os.path.normcase(os.path.abspath(f)) == os.path.normcase(os.path.abspath(p))), None)
            return self.json({"epochs": [e for e, _f in run], "own": own})
        if path == "/api/studio/lorafamily":         # which model a LoRA is for (the mix only takes this model's)
            from fizgig.families.registry import family_of_lora
            try:
                d = family_of_lora((qs.get("path") or [""])[0])
            except Exception:
                d = None
            return self.json({"key": d.key if d else "", "name": d.display_name if d else ""})
        if path == "/api/studio/report":             # the Profiler's HTML report for the loaded LoRA
            st = studio.status()
            rep = (st.get("profile") or {}).get("report") or ""
            if not rep or not os.path.isfile(rep):
                return self.json({"error": "no report"}, 404)
            with open(rep, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/studio/presets":            # your saved slider presets for this model
            key = (qs.get("family") or [""])[0]
            d = os.path.join(STUDIO_PRESETS, re.sub(r"[^A-Za-z0-9_.-]+", "_", key))
            try:
                names = sorted(f[:-5] for f in os.listdir(d) if f.lower().endswith(".json"))
            except OSError:
                names = []
            return self.json({"user": names})
        if path == "/api/prep/detector_import_status":
            from fizgig.dataset import detector_import
            return self.json(detector_import.status())
        if path == "/api/prep/options":            # Image Prep: its choices, and whether face tools are here
            from fizgig.dataset import prep as _prep
            return self.json({"modes": list(_prep.MODES), "megapixels": _prep.MEGAPIXELS,
                              "faces": _prep.FACE_TARGETS, "other": _prep.OTHER_TARGET,
                              "face_tools": prep_jobs.faces_available(),
                              "face_settings": prep_jobs.face_settings()})
        if path in ("/api/masks/edit/list", "/api/masks/edit/picture", "/api/masks/edit/mask",
                    "/api/masks/edit/watermark"):   # the mask editor
            from fizgig.web import mask_edit, image_edit
            folder, name = (qs.get("folder") or [""])[0], (qs.get("name") or [""])[0]
            if not folder or not os.path.isdir(folder):
                return self.json({"error": "Choose the training folder on the Start tab first."}, 400)
            try:
                if path == "/api/masks/edit/list":
                    return self.json({"pictures": mask_edit.listing(folder)})
                if path == "/api/masks/edit/picture":
                    return self._send(200, mask_edit.picture_jpeg(folder, name), "image/jpeg")
                if path == "/api/masks/edit/watermark":
                    data = image_edit.watermark_stroke_png(folder, name, (qs.get("pad") or [None])[0])
                    return self.json({"error": "no watermark"}, 404) if data is None else self._send(200, data, "image/png")
                data = mask_edit.mask_png(folder, name)
                return self.json({"error": "no mask"}, 404) if data is None else self._send(200, data, "image/png")
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/masks/info":              # Image Prep's Make masks card: what's there for this folder
            from fizgig.dataset import automask, charmask, watermark_install
            folder = (qs.get("folder") or [""])[0]
            pics = automask.pictures(folder) if folder and os.path.isdir(folder) else []
            have = sum(1 for p in pics if mask_for_stem(folder, os.path.splitext(os.path.basename(p))[0]))
            return self.json({"kinds": automask.KINDS, "available": automask.available(),
                              "model_here": os.path.isfile(automask.model_path(user_data.MODELS_DIR)),
                              "model_mb": automask.MODEL_MB, "pictures": len(pics), "with_mask": have,
                              "baselines": bool(prep_jobs.look_baselines(folder)) if folder else False,
                              "faces": prep_jobs.faces_available(), "sam": _sam_info(), "tagger": _tagger_info(),
                              "taggers": _taggers_info(),
                              "chars": _char_info(), "who": charmask.WHO, "drawn_kinds": charmask.KIND_LABELS_DRAWN,
                              "rmbg": _rmbg_info(), "watermark": watermark_install.info()})
        if path == "/api/prep/summary":            # the What will happen card
            from fizgig.dataset import prep as _prep
            g = lambda k, d="": (qs.get(k) or [d])[0]
            folder = g("folder")
            try:
                mp = float(g("mp", "1.0"))
                train = float(g("train_mp")) if g("train_mp") else None
            except ValueError:
                mp, train = 1.0, None
            face, find = _prep.migrate_target(g("face"), g("find"))   # an older build's "YOLO class: penis": Other…
            find = ", ".join(sammask_words(find)) if _prep.is_other(face) else ""
            r = _prep.summary(folder, g("mode", _prep.MODES[0]), g("replace") == "1", mp, train, find,
                              g("crops_only") == "1", _min_face(g("min_face")))
            try:
                names = os.listdir(folder)
            except OSError:
                names = []
            exts = {os.path.splitext(n)[1].lower() for n in names}
            r["audio_only"] = not r["count"] and bool(exts & {".wav", ".mp3", ".flac", ".m4a"})
            r["clips"] = sum(1 for n in names if n.lower().endswith(".mp4"))
            return self.json(r)
        if path == "/api/prep/training_crops":
            from fizgig.dataset import prepared_crops
            return self.json(prepared_crops.status((qs.get("folder") or [""])[0]))
        if path == "/api/prep/status":
            return self.json(prep_jobs.status(int((qs.get("since") or ["0"])[0] or 0)))
        if path == "/api/look/status":
            return self.json(prep_jobs.look_status())
        if path == "/api/captions/status":
            return self.json(captions.status())
        if path == "/api/runs":
            runs = history.runs()[:200]
            if (qs.get("summary") or [""])[0] == "1":
                return self.json({"runs": [_run_list_summary(r) for r in runs]})
            if (qs.get("details") or [""])[0] == "1":
                ids = set((qs.get("id") or [])[:12])
                return self.json({"runs": _run_list_details(runs, ids)})
            # Keep the existing API for older clients.
            return self.json({"runs": _run_list_details(runs)})
        if path == "/api/queue/item":                # a queued run's settings, for Edit
            it = webqueue.get((qs.get("id") or [""])[0])
            if it is None:
                return self.json({"error": "That run has left the queue."}, 404)
            return self.json({**{k: it.get(k) for k in ("id", "family", "image_folder", "lora")},
                              "values": {k: v for k, v in (it.get("values") or {}).items() if not str(k).startswith("__")},
                              "continues": bool((it.get("values") or {}).get("__continue"))})
        if path == "/api/runs/loss":                 # a run's loss by step (the loss graph); live=1: the run going now
            from fizgig.training import step_log
            live = (qs.get("live") or [""])[0] == "1"
            if live:
                with _lock:
                    folder, name = _run["output_dir"], _run["lora"]
                    best_mode = (_run.get("values") or {}).get("BEST_CHECKPOINT_MODE")
                    best_run_id = _run.get("history_id")
                    live_scope = (folder, name, best_run_id, _run.get("started_at"))
            else:
                rec = history.get((qs.get("id") or [""])[0]) or {}
                folder, name = rec.get("output_dir") or "", rec.get("lora") or ""
            data = step_log.read(step_log.graph_path(folder, name)) if folder and name else None
            if live and data:
                from fizgig.training.best_checkpoint import retained_checkpoint
                data["best_checkpoint"] = retained_checkpoint(folder, name, best_mode, run_id=best_run_id) if best_run_id else None
            data = data or {"points": [], "epochs": [], "steps": 0}
            if live and (qs.get("loss_protocol") or [""])[0] == "1":
                from fizgig.web.loss_transport import live_loss_transport, encode_response
                reply = live_loss_transport.response(live_scope, data, (qs.get("revision") or [""])[0])
                return self._send(200, encode_response(reply), "application/json; charset=utf-8")
            return self.json(data)
        if path == "/api/runs/image_loss":           # one run's per-image residuals by epoch (the loss watch's)
            from fizgig.web import image_loss
            run = history.get((qs.get("id") or [""])[0])
            d = get_family((run or {}).get("family") or "")
            res = image_loss.residuals(run.get("output_dir")) if run and d is not None and d.loss_watch else None
            if res is None:
                return self.json({"error": "This run has no per-image loss log."}, 404)
            pics = image_loss.image_paths(run, [im["key"] for im in res["images"]])
            queued, applied = image_loss.caption_state(run.get("output_dir"))
            return self.json({**res, "live": run.get("result") in ("running", "paused"),
                              "images": [{**im, "path": pics.get(im["key"], ""), "queued": im["key"] in queued,
                                          "applied": (applied.get(im["key"]) or [{}])[-1].get("epoch")}
                                         for im in res["images"]]})
        if path == "/api/runs/train_maps":           # one run's training maps (training/train_maps.py), by epoch
            from fizgig.training import train_maps
            from fizgig.web import image_loss
            run = history.get((qs.get("id") or [""])[0])
            k, t = (qs.get("key") or [None])[0], (qs.get("t") or [None])[0]
            try:
                res = train_maps.read(run.get("output_dir"), run.get("lora"), k, t) if run else None
            except ValueError:
                return self.json({"error": "bad noise level"}, 400)
            if res is None:
                return self.json({"error": "This run has no training maps."}, 404)
            if k is None:                            # the first ask: the pictures and epochs, no maps yet
                res["epochs"] = [{"epoch": e["epoch"], "maps": {}} for e in res["epochs"]]
            return self.json({**res, "live": run.get("result") in ("running", "paused"),
                              "images": image_loss.image_paths(run, res["keys"])})
        if path == "/api/runs/caption":              # one training image's caption, for the per-image editor
            from fizgig.web import image_loss
            run = history.get((qs.get("id") or [""])[0]) or {}
            text, ok = image_loss.read_caption(run, (qs.get("key") or [""])[0],
                                               captions.caption_ext((qs.get("ext") or [""])[0]))
            return self.json({"caption": text, "folder_ok": ok})
        if path == "/api/about":                     # ?check=1: look for a newer release again (the About box's)
            from fizgig.web import update_check
            if (qs.get("check") or [""])[0] == "1":
                update_check.start()
            from fizgig.web import pod_version
            return self.json({**about_info(), "release": update_check.status(),
                              "pod_version": pod_version.status() if on_pod() else None})
        if path == "/api/datasets":
            return self.json(list_datasets())
        if path == "/api/upload/status":
            try:
                mt = (qs.get("mtime") or [""])[0]
                return self.json(upload_status((qs.get("folder") or [""])[0], (qs.get("name") or [""])[0],
                                               bool((qs.get("single") or [""])[0]), int((qs.get("size") or ["0"])[0]),
                                               float(mt) if mt else None))
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/upload/root":
            return self.json({"root": uploads_root(), "set": bool(pref_path(load_prefs(), "input_dataset_dir")),
                              "local": self._local_viewer()})
        if path == "/api/pods":                      # the Pods tab: saved pods + the account's, each probed
            from fizgig.web import pod_stop, pods
            if on_pod():
                return self.json({"error": "The Pods tab is for the Fizgig on your own computer."}, 400)
            p = load_prefs()
            key = pod_stop.api_key(p)
            return self.json({**pods.listing(p, key, update_prefs, about_info()["commit"]), "key_saved": bool(key)})
        if path == "/api/lan/firewall":              # Preferences > Web UI: is Fizgig let through (Windows)?
            from fizgig.web import lan
            if not self._local_viewer():
                return self.json({"error": "Only on the computer Fizgig runs on."}, 403)
            return self.json(lan.firewall_status(self.server.server_address[1]))
        if path == "/api/pods/gpus":                 # the Pods tab's GPU picker: RunPod's cards, prices and stock
            from fizgig.web import pod_stop, pods
            if on_pod():
                return self.json({"error": "The Pods tab is for the Fizgig on your own computer."}, 400)
            try:
                return self.json(pods.offers(pod_stop.api_key(load_prefs()), (qs.get("dc") or [""])[0],
                                             (qs.get("count") or ["1"])[0]))
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/pods/probe":                # one pod, while it starts
            from fizgig.web import pods
            url = (qs.get("url") or [""])[0]
            if on_pod() or not url.startswith(("http://", "https://")):
                return self.json({"error": "no"}, 400)
            return self.json({"state": pods.probe(pods.parse(url)["url"])})
        if path == "/api/stats":
            with _lock:
                out = dict(_stats)
            out.update(_side_extras())
            return self.json(out)
        if path == "/api/run":
            with _lock:
                r = {k: v for k, v in _run.items() if k != "proc"}
                r["log_sequence"] = _log_n[0]
                r["running"] = _run["proc"] is not None and _run["proc"].poll() is None
                # Stop claims the run before taskkill/termination returns.
                # Keep the UI in its pending state until the stage watcher
                # acknowledges the process, even if poll() already says exited.
                r["stopping"] = _stop_pending(_run)
            r["resume"] = r.get("resume") if r["state"] == "paused" else ""
            if r["running"]:
                _save_stop_check(r)
            from fizgig.web import helpers
            r["move"] = helpers.move_status()
            _bd = get_family(r.get("family") or "")         # Move to...'s batch tick: why a batch can't go (or [])
            r["move_batch"] = form.batch_blockers(_bd, r.get("values") or {}) if _bd is not None else ["no run"]
            r["web_queue"] = webqueue.status()
            r["startup"] = _startup["offer"]
            from fizgig.web import pod_stop
            r["pod_stop"] = pod_stop.status()
            r["slider_live"] = _slider_live_status(r) if r["running"] else None
            r["perf"] = _perf_status(r)
            r["stage_eta"] = _stage_eta(r)
            return self.json(r)
        if path == "/api/log":
            return self._log_stream(int((qs.get("since") or ["0"])[0] or 0))
        if path == "/api/browse":
            return self._browse((qs.get("path") or [""])[0])
        if path == "/api/native_pick":              # the computer's own Open / folder window (this machine only)
            from fizgig.web import native_pick
            if not self._local_viewer():
                return self.json({"unavailable": True})
            return self.json(native_pick.pick((qs.get("path") or [""])[0], (qs.get("dir") or ["1"])[0] == "1"))
        if path == "/api/sample_safety":
            from fizgig.web import sample_safety
            p = (qs.get("path") or [""])[0]
            # A display-only feature: never scan arbitrary dataset or caption paths.
            if not load_prefs().get("blur_nsfw_samples") == "1":
                return self.json({"state": "disabled"})
            if (os.path.basename(os.path.dirname(os.path.abspath(p))).lower() != "sample"
                    or not sample_info(os.path.basename(p))
                    or os.path.splitext(p)[1].lower() not in _PIC or not os.path.isfile(p)):
                return self.json({"state": "unknown", "reason": "Not a recognized generated image sample."})
            return self.json(sample_safety.scan(p))
        if path == "/api/samples":
            return self._samples((qs.get("dir") or [""])[0], (qs.get("run") or [""])[0])
        if path == "/api/style":                    # the gallery's Style score (resumes the scorer when on)
            from fizgig.web import gallery_style
            return self.json(gallery_style.state((qs.get("dir") or [""])[0], (qs.get("run") or [""])[0],
                                                 (qs.get("dataset") or [""])[0]))
        if path == "/api/likeness":                 # the gallery's likeness scores (resumes the scorer)
            from fizgig.web import gallery_likeness
            return self.json(gallery_likeness.state((qs.get("dir") or [""])[0], (qs.get("run") or [""])[0],
                                                    (qs.get("dataset") or [""])[0],
                                                    paired=(qs.get("paired") or [""])[0] == "1"))
        if path == "/api/thumb":
            p = (qs.get("path") or [""])[0]
            if os.path.splitext(p)[1].lower() not in _PIC or not os.path.isfile(p):
                return self.json({"error": "not a picture"}, 404)
            try:
                requested = int((qs.get("size") or ["320"])[0])
            except (ValueError, TypeError):
                requested = 320
            # Rail sizes are 160/224/320. Waterfall remains 320. Bound
            # arbitrary requests to avoid huge image caches or decode spikes.
            data = _thumb(p, size=max(96, min(384, requested)))
            if data is None:
                return self._stream(p, attachment=False)
            return self._send(200, data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                              extra=[("Cache-Control", "private, max-age=3600")])
        if path == "/api/preview":
            # Ordinary Caption Workbench display only; the editor continues to
            # open the original full-resolution file from /api/media.
            p = (qs.get("path") or [""])[0]
            if os.path.splitext(p)[1].lower() not in _PIC or not os.path.isfile(p):
                return self.json({"error": "not a picture"}, 404)
            data = _thumb(p, size=1600)
            if data is None:
                return self._stream(p, attachment=False)
            return self._send(200, data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                              extra=[("Cache-Control", "private, max-age=3600")])
        if path == "/api/media":
            p = (qs.get("path") or [""])[0]
            if os.path.splitext(p)[1].lower() not in MEDIA or not os.path.isfile(p):
                return self.json({"error": "not a picture, sound or clip"}, 404)
            # in pieces, with byte ranges: songs and clips seek; kept by the browser when the page names its time
            return self._stream(p, attachment=False, keep=bool((qs.get("v") or [""])[0]))
        if path == "/api/checkpoints":
            return self._checkpoints((qs.get("dir") or [""])[0])
        if path == "/api/outputs":
            return self.json(list_outputs(fizgig_only=(qs.get("all") or ["0"])[0] != "1"))
        if path == "/api/outputs/previews":
            folder, name = (qs.get("dir") or [""])[0], (qs.get("name") or [""])[0]
            if os.path.abspath(folder) not in output_folders():
                return self.json({"error": "not an output folder"}, 404)
            try:
                zpath = samples_zip(folder, name)
            except ValueError as e:
                return self.json({"error": str(e)}, 404)
            try:
                return self._stream(zpath, filename=re.sub(r'[\\/:*?"<>|]+', "_", name) + "_previews.zip")
            finally:
                try:
                    os.remove(zpath)             # sent (or abandoned): it was only ever for this download
                except OSError:
                    pass
        if path == "/api/datasets/zip":            # a training folder (or its captions) to download
            folder = (qs.get("folder") or [""])[0]
            caps = (qs.get("captions") or ["0"])[0] == "1"
            try:
                zpath = dataset_zip(folder, caps, captions.caption_ext((qs.get("ext") or [""])[0]))
            except ValueError as e:
                return self.json({"error": str(e)}, 404)
            stem = re.sub(r'[\\/:*?"<>|]+', "_", os.path.basename(os.path.normpath(folder)) or "dataset")
            try:
                return self._stream(zpath, filename=f"{stem}_{'captions' if caps else 'dataset'}.zip")
            finally:
                try:
                    os.remove(zpath)
                except OSError:
                    pass
        if path == "/api/download":
            p = (qs.get("path") or [""])[0]
            if not p.lower().endswith(".safetensors") or not os.path.isfile(p):
                return self.json({"error": "not a checkpoint"}, 404)
            return self._stream(p)
        if path == "/api/captions/learning_status":
            # A live process, not an old run's saved log, decides whether to
            # turn on learning colors automatically in the Caption Workbench.
            from fizgig.web import caption_learning
            with _lock:
                proc = _run.get("proc")
                active_id = (_run.get("history_id") if proc is not None
                             and proc.poll() is None else None)
            review_id = (qs.get("run") or [""])[0]
            if review_id:
                # Use the recorded dataset, not a browser-supplied path. Full
                # history is required to avoid assigning a reused log to an older run.
                runs = history.runs()
                run = next((r for r in runs if r.get("id") == review_id), None)
                if not run:
                    return self.json({"error": "That training run is no longer in history."}, 404)
                if not os.path.isdir(run.get("image_folder") or ""):
                    return self.json({"error": "That run’s dataset folder is not available on this machine."}, 404)
                folder = os.path.normcase(os.path.abspath(run.get("output_dir") or "."))
                peers = [r for r in runs if os.path.normcase(os.path.abspath(r.get("output_dir") or ".")) == folder]
                data = caption_learning.review_snapshot(run, peers, get_family, active_run_id=active_id)
                return self.json(data) if data else self.json({"error": "Loss review is not available for that run."}, 404)
            return self.json(caption_learning.snapshot(
                (qs.get("folder") or [""])[0], history.runs()[:200],
                get_family, active_run_id=active_id))
        if path == "/api/captions/live_status":
            folder = os.path.realpath((qs.get("folder") or [""])[0] or "")
            with _lock:
                rid = _run.get("history_id")
                live = _run.get("proc") is not None and _run["proc"].poll() is None
            rec = history.get(rid) if live and rid else None
            status = {"requires_restart": False, "unscheduled_count": 0, "unscheduled_examples": []}
            if rec and folder and folder == os.path.realpath(str(rec.get("image_folder") or "")):
                path_status = os.path.join(str(rec.get("output_dir") or ""), "loss_log",
                                           "live_dataset_status.json")
                try:
                    with open(path_status, encoding="utf-8") as f:
                        status = json.load(f)
                except (OSError, ValueError):
                    pass
            return self.json(status)
        if path == "/api/captions/duplicates/status":
            from fizgig.web import caption_duplicates
            folder = (qs.get("folder") or [""])[0]
            return self.json(caption_duplicates.status(folder,
                (qs.get("strictness") or ["4"])[0], (qs.get("offset") or ["0"])[0]))
        if path == "/api/captions/removed":
            from fizgig.web import removed_images
            folder = (qs.get("folder") or [""])[0]
            if not folder or not os.path.isdir(folder):
                return self.json({"error": "Dataset folder not found"}, 400)
            return self.json({"items": removed_images.listing(folder, captions.caption_ext(
                (qs.get("ext") or [".txt"])[0]))})
        if path == "/api/captions/reviews":
            from fizgig.web import caption_review
            try:
                return self.json({"reviewed": caption_review.reviewed((qs.get("folder") or [""])[0])})
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/captions/scan":
            return self._caption_scan_stream((qs.get("folder") or [""])[0],
                                             (qs.get("ext") or [".txt"])[0],
                                             (qs.get("family") or [""])[0],
                                             (qs.get("id") or [""])[0])
        if path == "/api/captions":
            return self._captions((qs.get("folder") or [""])[0], (qs.get("ext") or [".txt"])[0],
                                  (qs.get("family") or [""])[0], subs=(qs.get("subs") or [""])[0] == "1",
                                  skip=qs.get("skip") or ())
        return self.json({"error": "not found"}, 404)

    def _log_stream(self, since):
        """Server-sent events: every console line after `since`, then new ones as they arrive."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = since
        try:
            while True:
                with _lock:
                    fresh = [(n, t) for n, t in _log if n > last]
                    if not fresh:
                        _log_event.wait(timeout=15)
                        fresh = [(n, t) for n, t in _log if n > last]
                if fresh:
                    for n, t in fresh:
                        self.wfile.write(f"id: {n}\ndata: {json.dumps(t)}\n\n".encode("utf-8"))
                    last = fresh[-1][0]
                else:
                    self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _local_viewer(self):
        """The page is open on the machine running Fizgig (a browser there needs no uploads: Choose reaches the
        same files). Through a proxy (a pod) it never is."""
        return (self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")
                and not self.headers.get("X-Forwarded-For"))

    def _browse(self, target):
        from fizgig.web import drives
        if target == drives.DRIVES:                  # This computer: every drive / mounted disk
            return self.json({"path": drives.DRIVES, "label": "This computer", "parent": "",
                              "dirs": drives.listing(), "files": [], "places": self._places()})
        target = target or BASE_DIR
        if not os.path.isdir(target):
            target = os.path.dirname(target) if os.path.isdir(os.path.dirname(target)) else BASE_DIR
        dirs, files = [], []
        try:
            for e in sorted(os.scandir(target), key=lambda e: e.name.lower()):
                if e.name.startswith("."):
                    continue
                isdir = e.is_dir()
                item = {"name": e.name, "path": e.path}
                try:                                 # dates and size for the picker's columns (stat is cached on Windows)
                    st = e.stat()
                    item["mtime"] = st.st_mtime
                    item["ctime"] = getattr(st, "st_birthtime", None) or (st.st_ctime if os.name == "nt" else None)
                    if not isdir:
                        item["size"] = st.st_size
                except OSError:
                    pass
                (dirs if isdir else files).append(item)
        except OSError:
            pass
        parent = os.path.dirname(target)
        return self.json({"path": target, "parent": parent if parent != target else drives.DRIVES,   # a root: Up = the drives
                          "dirs": dirs, "files": files[:2000], "places": self._places()})

    def _places(self):
        from fizgig.web import drives
        last_out = (load_state().get("values") or {}).get("LORA_OUTPUT_DIR") or default_output_dir()
        places = [("Training data", uploads_root()), ("Trained LoRAs", last_out), ("Uploaded files", UPLOAD_FILES),
                  ("Fizgig", BASE_DIR)]
        return [{"name": n, "path": p} for n, p in places if os.path.isdir(p)] + [{"name": "This computer",
                                                                                   "path": drives.DRIVES}]

    def _samples(self, folder, run=""):
        """A sample folder's previews, newest first, each with its run, epoch, prompt number and strength; `runs` the
        runs that have previews here (newest first). With run: only that run's, and the prompts it used."""
        try:
            items = [e for e in os.scandir(folder) if os.path.splitext(e.name)[1].lower() in MEDIA]
        except OSError:
            return self.json({"items": [], "runs": [], "prompts": []})
        items.sort(key=lambda e: e.stat().st_mtime, reverse=True)
        infos = {e.name: sample_info(e.name) for e in items}
        runs = list(dict.fromkeys(infos[e.name]["run"] for e in items if infos[e.name]))
        if run:
            items = [e for e in items if infos[e.name].get("run") == run]
        out = pair_songs([(e.name, e.path, {"time": e.stat().st_mtime, **infos[e.name]}) for e in items[:1500]])
        from fizgig.web import stars
        starred = stars.read(folder)
        for it in out:
            it["starred"] = it["name"] in starred
        by_epoch = epoch_prompts(folder, run) if run else {}
        rounds = round_prompts(folder, run) if run else []
        for it in out:                       # each picture's own prompt, as its round recorded it before rendering
            p = picture_prompt(rounds, it.get("name"), it.get("epoch"), it.get("idx")) if rounds else None
            if p is not None:
                it["prompt"] = p
        try:
            with open(os.path.join(folder, f".previews_{run}.json"), encoding="utf-8") as f:
                mode = json.load(f) if run else None
        except (OSError, ValueError):
            mode = None
        newest = by_epoch[max(by_epoch, key=int)] if by_epoch else None
        out_dir = os.path.dirname(folder.rstrip("\\/"))
        return self.json({"items": out[:1000] if run else out[:300], "runs": runs, "epoch_prompts": by_epoch,
                          # the run's own training folder (its record): its likeness photos and Style score use it
                          "dataset": history.image_folder_of(run, out_dir) if run else "",
                          "loras": self._epoch_loras(os.path.dirname(folder.rstrip("\\/")), run, infos) if run else {},
                          "preview_mode": mode if isinstance(mode, dict) else None,
                          "preview_labels": preview_labels(mode),
                          "prompts": newest or (run_prompts(os.path.dirname(folder.rstrip("\\/")), run) if run else [])})

    @staticmethod
    def _epoch_loras(out_dir, run, infos):
        """{epoch: the LoRA file saved at it} for a run's previews: <run>-NNNNNN.safetensors, and the run's final
        <run>.safetensors for its last previewed epoch when that one has no numbered file (fine-tunes left out)."""
        found = {}
        try:
            for e in os.scandir(out_dir):
                m = _CKPT.match(e.name[:-len(".safetensors")]) if e.name.lower().endswith(".safetensors") else None
                if m and m.group(1) == run and m.group(2):
                    found[int(m.group(2))] = e.path
        except OSError:
            return {}
        epochs = [i["epoch"] for i in infos.values() if i and i.get("run") == run and i.get("epoch") is not None]
        final = os.path.join(out_dir, run + ".safetensors")
        if epochs and max(epochs) not in found and os.path.isfile(final):
            found[max(epochs)] = final
        return {str(k): p for k, p in found.items() if _checkpoint_kind(p) != "finetune"}

    def _checkpoints(self, folder):
        """The run's saved LoRAs / checkpoints in its output folder, newest first."""
        try:
            items = [e for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(".safetensors")]
        except OSError:
            return self.json({"items": []})
        now, stats = time.time(), []
        for e in items:
            try:                                 # one deleted while this reads (a run moved away clears its files)
                st = e.stat()
            except OSError:
                continue
            if now - st.st_mtime > 5:            # not one still being written
                stats.append((e, st))
        stats.sort(key=lambda x: x[1].st_mtime, reverse=True)
        base = lambda n: (lambda m: m.group(1) if m else n)(_CKPT.match(n[:-len(".safetensors")]))
        out = [{"name": e.name, "path": e.path, "size": st.st_size, "time": st.st_mtime,
                "kind": _checkpoint_kind(e.path, st), "run": base(e.name)} for e, st in stats]
        from fizgig.web import stars                  # a star on the epoch's own preview (stars.starred_checkpoints)
        starred = stars.starred_checkpoints(folder, out, sample_info)
        for it in out:
            it["starred"] = it["name"] in starred
        return self.json({"items": out})

    def _captions(self, folder, ext, family="", subs=False, skip=()):
        """Return a complete current listing; only unchanged file contents are cached."""
        from fizgig.dataset.image_dataset import superseded_stems
        from fizgig.web.caption_index import FolderIndex
        if not os.path.isdir(folder):
            return self.json({"items": []})
        out = []
        db = user_file("caption_index_v1.sqlite3")
        for rel, d in [("", folder)] + (launch.subfolders(folder, skip) if subs else launch.prep_subfolders(folder)):
            try:
                gone = superseded_stems(d)
                with FolderIndex(db, d) as index:
                    names = sorted(n for n in index.names if os.path.splitext(n)[0] not in gone)
                    out.extend(self._indexed_caption_entries(index, names, ext, family, rel))
            except OSError:
                continue
        items = pair_songs(out)
        from fizgig.dataset import detail_crops
        big = detail_crops.largest(folder)
        if big:
            crops = self._caption_items(big, None, ext, family)
            items += [{**it, "crop": os.path.basename(big)} for it in crops]
        return self.json({"items": items})

    def _caption_entry_plan(self, folder, names, family, rel="", cancel=None):
        """Metadata-free listing shared with the complete and streaming paths."""
        keep = _caption_media_filter(names, family)
        lower = {n.lower(): n for n in names}
        sub_masks = indexed_sub_masks(folder)
        for n in names:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Caption indexing canceled")
            stem, e = os.path.splitext(n)
            if e.lower() not in (MEDIA - {".gif", ".webm"}) or not keep(n) or is_mask_file(n):
                continue
            p = os.path.join(folder, n)
            mask = mask_for_stem(folder, stem, lower, sub_names=sub_masks)
            yield (f"{rel}/{n}" if rel else n, p,
                   {**({"sub": rel} if rel else {}), **({"mask": os.path.basename(mask)} if mask else {})})

    def _indexed_caption_entries(self, index, names, ext, family, rel=""):
        out = []
        for name, p, extra in self._caption_entry_plan(index.folder, names, family, rel):
            n = os.path.basename(p)
            stem, e = os.path.splitext(n)
            text = index.read(stem + ext, "caption", captions.read_text)
            size = index.read(n, "upright-size-v1", _media_size) if e.lower() not in _AUDIO else None
            out.append((name, p, {"caption": text, "size": size, **extra}))
        return out

    def _caption_scan_events(self, folder, ext, family, cancel):
        """Stream exact, ordered Workbench rows in bounded batches.

        Enumerate first, without opening image headers. Pair media companions
        before reading their metadata. Only the first small batch is needed
        for the read-only browser; the rest is indexed progressively.
        """
        from fizgig.dataset.image_dataset import superseded_stems
        from fizgig.dataset import detail_crops
        from fizgig.web.caption_index import FolderIndex

        def check():
            if cancel.is_set():
                raise InterruptedError("Caption indexing canceled")

        yield {"type": "discovering"}
        plans = []
        if os.path.isdir(folder):
            folders = [(rel, d, None) for rel, d in [("", folder)] + launch.prep_subfolders(folder)]
            big = detail_crops.largest(folder)
            if big:
                folders.append(("", big, os.path.basename(big)))
            for rel, d, crop in folders:
                check()
                gone = superseded_stems(d) if crop is None else set()
                names = []
                with os.scandir(d) as entries:
                    for entry in entries:
                        check()
                        if os.path.splitext(entry.name)[0] not in gone:
                            names.append(entry.name)
                names.sort()
                rows = pair_songs(list(self._caption_entry_plan(d, names, family, rel, cancel)), include_duration=False)
                if crop is not None:
                    for row in rows:
                        row["crop"] = crop
                plans.append((d, rows))
        total = sum(len(rows) for _, rows in plans)
        yield {"type": "manifest", "total": total}
        scanned = 0
        db = user_file("caption_index_v1.sqlite3")
        for d, rows in plans:
            check()
            if not rows:
                continue
            with FolderIndex(db, d) as index:
                start = 0
                while start < len(rows):
                    check()
                    batch = rows[start:start + (24 if scanned == 0 else 64)]
                    names = [os.path.basename(row["path"]) for row in batch]
                    texts = index.read_many([(os.path.splitext(n)[0] + ext, "caption", captions.read_text)
                                             for n in names], cancel)
                    image_names = [n for n in names if os.path.splitext(n)[1].lower() not in _AUDIO]
                    sizes = iter(index.read_many([(n, "upright-size-v1", _media_size) for n in image_names], cancel))
                    for row, n, caption in zip(batch, names, texts):
                        check()
                        audio = os.path.splitext(n)[1].lower() in _AUDIO
                        row["caption"] = caption
                        row["size"] = None if audio else next(sizes)
                        if audio:
                            row["duration"] = _audio_seconds(row["path"])
                    start += len(batch)
                    scanned += len(batch)
                    yield {"type": "batch", "items": batch, "scanned": scanned, "total": total}
        check()
        yield {"type": "done", "total": total}

    def _caption_scan_stream(self, folder, ext, family, scan_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,100}", scan_id):
            return self.json({"error": "Invalid caption scan ID"}, 400)
        cancel = threading.Event()
        with _caption_scan_lock:
            if scan_id in _caption_scans or len(_caption_scans) >= 8:
                return self.json({"error": "Too many active caption scans; retry."}, 409)
            _caption_scans[scan_id] = cancel

        def emit(event):
            self.wfile.write((json.dumps(event, default=str) + "\n").encode("utf-8"))
            self.wfile.flush()

        events = self._caption_scan_events(folder, ext, family, cancel)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-transform")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            for event in events:
                if cancel.is_set():
                    break
                emit(event)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, InterruptedError):
            pass
        except Exception as error:
            logger.exception("Caption dataset scan")
            try:
                emit({"type": "error", "error": str(error)})
            except OSError:
                pass
        finally:
            cancel.set()
            events.close()
            with _caption_scan_lock:
                _caption_scans.pop(scan_id, None)

    def _caption_items(self, folder, names, ext, family):
        from fizgig.web.caption_index import FolderIndex
        with FolderIndex(user_file("caption_index_v1.sqlite3"), folder) as index:
            return pair_songs(self._indexed_caption_entries(
                index, sorted(index.names) if names is None else names, ext, family))

    # -- POST
    def do_POST(self):
        self._guarded(self._post)

    def do_GET(self):
        self._guarded(self._get)

    def _guarded(self, handle):
        """A request that fails inside Fizgig still gets an answer - the error, said - so the page shows what went
        wrong instead of the browser's bare "Failed to fetch"."""
        try:
            return handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                  # the page went away mid-answer: nobody to tell
        except Exception as e:
            logger.exception(f"{self.command} {self.path}")
            try:
                self.json({"error": f"Fizgig hit an error doing that ({type(e).__name__}: {e})."}, 500)
            except Exception:
                pass

    def _app_window(self):
        """A call from the Fizgig window that started this server: it carries that window's key."""
        key = os.environ.get("FIZGIG_APP_KEY", "")
        return bool(key) and hmac.compare_digest(self.headers.get("X-Fizgig-App-Key") or "", key)

    def _post(self):
        if not self._host_ok():
            return self.json({"error": "bad host"}, 403)
        path = urlparse(self.path).path
        if not self._await_startup():
            return
        if path in ("/api/app/busy", "/api/app/stop_run"):   # the window, closing: is a run training? stop it
            if not self._app_window():
                return self.json({"error": "no"}, 403)
            with _lock:
                busy = _app_run_busy()
                lora = _run.get("lora") or ""
            if path == "/api/app/busy":
                # for the window's question on quitting: where the run is saved, and what waits behind it
                saved, of, queued = 0, 0, len(webqueue.status()["items"])
                if busy:
                    with _lock:
                        out, vals, began = _run.get("output_dir") or "", dict(_run.get("values") or {}), \
                            _run.get("started_at") or 0
                    rec = history.get(_run.get("history_id")) or {}
                    fdesc = get_family(_run.get("family") or "")
                    if fdesc is not None and fdesc.finetune and form._kind(fdesc, vals) == "finetune":
                        # a fine-tune saves checkpoints, not states: its newest one's epoch
                        m = re.search(r"-(\d{6})\.safetensors$", launch.latest_ft_checkpoint(out, lora))
                    else:
                        m = re.search(r"-(\d{6})-state$", launch.latest_state(out, lora, rec.get("started_at") or began))
                    saved = int(m.group(1)) if m else 0
                    try:
                        of = int(str(total_epochs(vals) or "0").strip())
                    except ValueError:
                        of = 0
                # page_age: seconds since a page last asked for anything (None: none yet), for a window that gave
                # way to the browser - it stops the server once the browser is closed and nothing trains (#406)
                background_busy = _app_background_busy()
                return self.json({"background_busy": background_busy, "training": busy, "lora": lora, "saved": saved, "of": of, "queued": queued,
                                  "page_age": round(time.time() - _page_seen[0], 1) if _page_seen[0] else None})
            if busy:                              # cut off by quitting: offered again at the next start
                with _lock:
                    cut = str(_run.get("history_id") or "")
                save_state({"interrupted": cut})
            return self.json({"stopped": _stop_and_wait()})
        if path == "/api/login":
            if self.headers.get("X-Fizgig-Token") != TOKEN:
                return self.json({"error": "Reload the page."}, 403)
            self._body_cache = self._body()
            pwd = str(self._body_cache.get("password") or "")
            if self.password:
                # wrong guesses lock out only the device making them, for longer each time (1 s, 2 s, ... 60 s),
                # forgotten after 15 minutes; nothing waits while holding the lock, so the owner's own login on
                # another device is never held up. Bytes, so a non-ASCII password compares.
                # on a pod everyone arrives through RunPod's proxy (one address), so the visitor is the address the
                # proxy adds - the LAST in X-Forwarded-For (earlier ones are whatever the visitor sent). Off a pod the
                # header could be forged outright, so the connection's own address counts.
                fwd = (self.headers.get("X-Forwarded-For") or "").split(",")[-1].strip() if on_runpod() else ""
                if on_vast() and self.client_address[0] == "127.0.0.1":   # through the Vast image's https tunnel:
                    fwd = (self.headers.get("Cf-Connecting-Ip") or "").strip()  # Cloudflare names the visitor
                ip, now = fwd or self.client_address[0], time.time()
                with _login_lock:
                    n, until, last = _login_fails.get(ip, (0, 0.0, 0.0))
                    if now - last > 900:
                        n, until = 0, 0.0
                    if now < until:
                        return self.json({"error": f"Too many wrong passwords. Try again in {int(until - now) + 1} s."},
                                         429)
                    if not hmac.compare_digest(pwd.encode("utf-8"), self.password.encode("utf-8")):
                        n += 1
                        _login_fails[ip] = (n, now + min(60.0, float(n)), now)
                        if len(_login_fails) > 1000:                  # many addresses: keep the recent ones
                            for k in sorted(_login_fails, key=lambda k: _login_fails[k][2])[:500]:
                                _login_fails.pop(k, None)
                        return self.json({"error": "Wrong password."}, 401)
                    _login_fails.pop(ip, None)
            return self.json({"ok": True}, extra=[self._cookie(remember=bool(self._body_cache.get("remember")))])
        if not self._api_ok():
            return None
        if path == "/api/upload":                    # a raw file body, not JSON
            qs = parse_qs(urlparse(self.path).query)
            try:
                d = _save_upload((qs.get("folder") or [""])[0], (qs.get("name") or [""])[0], self.rfile,
                                 int(self.headers.get("Content-Length") or 0), single=bool(qs.get("single")))
                if qs.get("single"):
                    d["path"] = os.path.join(d["folder"], d["saved"][0])
                return self.json(d)
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/upload/chunk":               # one piece of a resumable upload
            qs = parse_qs(urlparse(self.path).query)
            g = lambda k: (qs.get(k) or [""])[0]
            try:
                d = save_chunk(g("folder"), g("name"), self.rfile, int(self.headers.get("Content-Length") or 0),
                               int(g("offset") or 0), int(g("total") or 0), single=bool(g("single")),
                               mtime=float(g("mtime")) if g("mtime") else None)
                if d.get("saved") and g("single"):
                    d["path"] = os.path.join(d["folder"], d["saved"][0])
                return self.json(d)
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/helpers/deliver":            # a picture a helper made for one of this run's rounds
            from fizgig.web import helpers
            qs = parse_qs(urlparse(self.path).query)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                return self.json(helpers.deliver((qs.get("round") or [""])[0], (qs.get("name") or [""])[0],
                                                 self.rfile.read(n)))
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/helpers/share_deliver":      # a piece of a pulling helper's share LoRA for an epoch
            from fizgig.web import helpers
            qs = parse_qs(urlparse(self.path).query)
            g = lambda k: (qs.get(k) or [""])[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                return self.json(helpers.share_deliver(g("epoch"), int(g("offset") or 0), self.rfile.read(n),
                                                       done=g("done") == "1", steps=int(g("steps") or 0),
                                                       seconds=float(g("seconds") or 0), name=g("name"),
                                                       launch=g("launch")))
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        if path == "/api/helper/speed":               # a link test's upload: read and dropped
            n = int(self.headers.get("Content-Length") or 0)
            while n > 0:
                n -= len(self.rfile.read(min(n, 1 << 20)) or b"x" * n)
            return self.json({"ok": True})
        if path == "/api/helper/put":                 # a piece of a file a lead sends this helper (web/helpers.py)
            from fizgig.web import helpers
            qs = parse_qs(urlparse(self.path).query)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                return self.json(helpers.put((qs.get("name") or [""])[0], int((qs.get("offset") or ["0"])[0]),
                                             self.rfile.read(n)))
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        b = self._body()
        if path == "/api/captions/scan_cancel":
            with _caption_scan_lock:
                event = _caption_scans.get(str(b.get("id") or ""))
                if event is not None:
                    event.set()
            return self.json({"canceled": event is not None})
        if path in ("/api/notifications", "/api/notifications/test"):
            try:
                if path.endswith("/test"):
                    push_notifications.test()
                    return self.json({"ok": True})
                return self.json(push_notifications.configure(b))
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
        if path.startswith("/api/helper/") or path.startswith("/api/helpers/"):
            from fizgig.web import helpers
            try:
                if path == "/api/helper/models":
                    return self.json(helpers.models(str(b.get("family") or ""), b.get("job"), bool(b.get("fetch"))))
                if path == "/api/helper/submit":
                    return self.json(helpers.submit(b))
                if path == "/api/helper/drop":
                    return self.json(helpers.drop(str(b.get("job") or ""), str(b.get("lora") or "")))
                if path == "/api/helpers/add":
                    return self.json(helpers.add(b.get("url"), b.get("password")))
                if path == "/api/helpers/remove":
                    return self.json(helpers.remove(str(b.get("id") or "")))
                if path == "/api/helpers/fetch":
                    return self.json(helpers.fetch_models(str(b.get("id") or "")))
                if path == "/api/helpers/set":
                    return self.json(helpers.set_jobs(str(b.get("id") or ""), b.get("previews"), b.get("share"),
                                                      b.get("every"), b.get("send_cache"), b.get("wait")))
                if path == "/api/helpers/check":
                    return self.json(helpers.check_picture(str(b.get("id") or "")))
                if path == "/api/helpers/remote":         # another computer's run's checkpoints, to try prompts here
                    return self.json(helpers.remote_checkpoints(b.get("url"), str(b.get("password") or "")))
                if path == "/api/helper/share_start":
                    return self.json(helpers.share_start(b))
                if path == "/api/helpers/move":           # this computer's run: carry on training on a helper
                    return self.json(helpers.move_start(str(b.get("id") or ""), bool(b.get("now")), b.get("home", True) is not False,
                                                        bool(b.get("batch"))))
                if path == "/api/helpers/move_back":      # a run moved to a helper: back here, to carry on training
                    return self.json(helpers.move_back(bool(b.get("now")), bool(b.get("delete"))))
                if path == "/api/helpers/move_clear":
                    return self.json(helpers.move_clear(bool(b.get("here"))))
                if path == "/api/helper/move_in":         # a run moving here from another computer
                    return self.json(helpers.move_in(b))
                if path == "/api/helper/move_out":        # a run moved here going back: paused, its files listed
                    return self.json(helpers.move_out(b))
                if path == "/api/helpers/link":          # a helper's link: speeds typed in (Mb/s), or measured again
                    return self.json(helpers.link(b.get("url"), b.get("up"), b.get("down")))
                if path == "/api/helper/share_probe":     # can this computer make a lead's cache itself
                    return self.json(helpers.share_probe(b.get("family"), b.get("shas") or {}))
                if path == "/api/helper/share_job":
                    return self.json(helpers.share_job(b))
                if path == "/api/helper/share_cancel":
                    return self.json(helpers.share_cancel(b.get("tag"), b.get("epoch") or 0))
                if path == "/api/helper/share_stop":
                    return self.json(helpers.share_stop(str(b.get("tag") or "")))
                if path == "/api/helpers/local":          # this computer's other GPU as a helper, or not
                    return self.json(helpers.local_start(b.get("index")) if b.get("on") else helpers.local_stop())
                if path == "/api/helpers/home":           # a pod's checkpoints home as they're saved; delete it after
                    return self.json(helpers.home_set(b.get("url"), b.get("on"), b.get("previews"), b.get("delete"),
                                                      str(b.get("password") or "")))
                if path == "/api/helpers/remote_get":
                    return self.json(helpers.remote_get(b.get("url"), b.get("items") or [], str(b.get("run") or ""),
                                                        str(b.get("family") or "")))
                if path == "/api/helpers/share_hello":
                    return self.json(helpers.share_hello(b))
                if path == "/api/helpers/share_next":
                    return self.json(helpers.share_next(b))
                if path == "/api/helpers/share_fail":
                    return self.json(helpers.share_fail(b.get("epoch"), str(b.get("error") or "")))
                if path == "/api/helpers/pull":
                    return self.json(helpers.pull(b))
                if path == "/api/helpers/finish":
                    return self.json(helpers.finish(str(b.get("round") or ""), bool(b.get("ok")),
                                                    str(b.get("error") or "")))
                if path == "/api/helpers/help":
                    return self.json(helpers.help_start(b.get("url"), b.get("password") or "",
                                                        str(b.get("mode") or "previews")) if b.get("on")
                                     else helpers.help_stop())
                return self.json({"error": "That isn't built yet."}, 400)
            except (ValueError, OSError) as e:
                return self.json({"error": str(e)}, 400)
        try:
            if path == "/api/form/vram":
                from fizgig.web import batch_plan
                with _lock:
                    busy = (_run["proc"] is not None and _run["proc"].poll() is None
                            or _run["state"] in ("starting", "running"))
                if busy:
                    return self.json({"unavailable": True, "busy": True, "reason": "Memory estimate paused during training. It will refresh when the run ends."})
                return self.json(batch_plan.poll_preview(str(b.get("token") or "")))
            if path == "/api/form/state":
                if b.get("family") == refmod.KEY:
                    return self.json(form.refmod_state(b.get("values") or {}, b.get("image_folder") or ""))
                desc = get_family(b.get("family", ""))
                if desc is None:
                    return self.json({"error": "unknown family"}, 400)
                prefs = load_prefs()
                cap = captioner_for(prefs)
                sp = desc.preview_speed()
                spf = pref_path(prefs, sp.pref_key) if sp is not None and sp.pref_key else ""
                ck = desc.preview_checkpoint()
                ckf = pref_path(prefs, ck[0].pref_key) if ck else ""
                try:
                    vals, model_inputs, migrated_precision = _form_model_inputs(
                        desc, b.get("values"), b.get("queue_id"), prefs, run_context=b.get("run_context") is True)
                except ValueError as exc:
                    # Keep the existing form usable while the user corrects a rejected pin.
                    vals = _draft_values(b.get("values"))
                    model_inputs, migrated_precision = {}, False
                    pin_error = str(exc)
                else:
                    pin_error = ""
                prepared_defaults = {}
                if b.get("run_context") is not True:
                    vals = _gate_experimental_rehearsal(b.get("family"), vals, prefs)
                    if desc.key == "krea2" and not b.get("queue_id"):
                        from fizgig.dataset import prepared_crops
                        prepared_defaults = prepared_crops.setup_defaults(b.get("image_folder"), vals)
                        vals.update(prepared_defaults)
                lk = desc.preview_look()
                lkf = launch.look_path(desc, {"models": {lk.pref_key: pref_path(prefs, lk.pref_key)}}) if lk else ""
                dit = next((f.pref_key for f in desc.model_files if f.role == "dit"), "")
                st = form.state(desc, vals, b.get("image_folder") or "",
                                captioner=cap if cap and os.path.isfile(cap) else "",
                                recaption_with=recaption_with(cap if cap and os.path.isfile(cap) else ""),
                                speed_file=bool(spf and os.path.isfile(spf)),
                                speed_missing=spf if spf and not os.path.isfile(spf) else "",
                                checkpoint_file=bool(ckf and os.path.isfile(ckf)),
                                base_file=model_inputs.get(dit, "") if dit else "",
                                checkpoint_path=ckf if ckf and os.path.isfile(ckf) else "",
                                look_file=bool(lkf and os.path.isfile(lkf)), look_fetch=_look_fetch(desc, vals, lkf))
                st["force"] = {**prepared_defaults, **st["force"]}
                if desc.key == "krea2" and vals.get("__prepared_crop_revision"):
                    from fizgig.dataset import prepared_crops
                    reviewed = prepared_crops.status(b.get("image_folder"))
                    if reviewed.get("prepared"):
                        if reviewed["settings"]["detail"] and vals.get("DETAIL_CROPPING"):
                            st["notes"]["DETAIL_CROPPING"] = "Prepared in Image Prep · uses reviewed crops."
                        if reviewed["settings"]["rare"] and vals.get("RARE_TARGETING"):
                            st["notes"]["RARE_TARGETING"] = "Prepared in Image Prep · uses reviewed crops."
                if migrated_precision:
                    st["force"]["FAMILY_PRECISION"] = vals["FAMILY_PRECISION"]
                    st["force"]["__legacy_nf4_migrated"] = True
                if migrated_precision or (not b.get("queue_id") and vals.get("__legacy_nf4_migrated")
                                           and launch.precision_key(desc, vals.get("FAMILY_PRECISION")) == "auto"):
                    from fizgig.krea2.refined_int4_archive import LEGACY_NF4_NOTICE
                    st["notes"]["FAMILY_PRECISION"] = LEGACY_NF4_NOTICE
                if getattr(desc, "preview_small_card_option", 0):   # Faster, smaller previews: cards under 20 GB
                    vt = _stats["vram"][1]
                    if vt and vt / 1e9 >= 20.0 and "FAMILY_PREVIEW_SMALL" not in st["hidden"]:
                        st["hidden"] = sorted([*st["hidden"], "FAMILY_PREVIEW_SMALL"])
                    elif (vt and vt / 1e9 < 20.0 and not vals.get("_chosen_FAMILY_PREVIEW_SMALL")
                          and not vals.get("FAMILY_PREVIEW_SMALL")):
                        st["force"]["FAMILY_PREVIEW_SMALL"] = True   # on for a card under 20 GB until they choose
                if st["kind"] in ("standard", "finetune"):     # the Subjects card: what each folder trains as
                    mpn = _multi_person_notes(vals, b.get("image_folder") or "",
                                              multi_person=st["kind"] == "standard" and
                                              bool(vals.get("FAMILY_MULTI_PERSON")))
                    st["placeholders"] = mpn.pop("__placeholders", {})
                    st["notes"].update(mpn)
                # Start still needs authoritative forced values and visibility.
                # Only the initial hidden view can omit the display estimates.
                if b.get("defer_preview") is True:
                    st["preview_deferred"] = True
                    st["vram_plan"] = {"pending": True}
                    return self.json(st)
                from fizgig.web import batch_plan
                with _lock:
                    busy = (_run["proc"] is not None and _run["proc"].poll() is None
                        or _run["state"] in ("starting", "running"))
                    cache_epoch = _run.get("started_at")
                if pin_error:
                    st["vram_plan"], vpending = {"unavailable": True, "reason": pin_error}, False
                else:
                    st["vram_plan"], vpending = batch_plan.preview(
                        desc, {**vals, **st.get("force", {}), "image_folder": b.get("image_folder") or "",
                               "cache_root": pref_path(prefs, "cache_dir"),
                               "vram_reclaim": {k: prefs.get(k, d) for k, d in launch.RECLAIM_PREF_DEFAULTS.items()}},
                        gpu_env(dict(os.environ, PYTHONPATH=os.path.join(BASE_DIR, "src")), prefs),
                        busy=busy, files=batch_plan.models(desc, model_inputs.get),
                        margin_gb=prefs.get("vram_margin_gb"), cache_epoch=cache_epoch)
                # The memory panel has a dedicated, fast result channel.
                st["vram_pending"] = vpending
                if desc.batch_training and desc.key != "krea2" and "BATCH_SIZE" not in st["disabled"]:   # Krea 2 uses the resolved memory graph instead
                    from fizgig.web import batch_plan
                    with _lock:
                        busy = (_run["proc"] is not None and _run["proc"].poll() is None
                                or _run["state"] in ("starting", "running"))
                        cache_epoch = _run.get("started_at")
                    bn, bpend = batch_plan.line(desc, {**vals, "vram_reclaim": {
                        k: prefs.get(k, d) for k, d in launch.RECLAIM_PREF_DEFAULTS.items()}},
                        gpu_env(dict(os.environ, PYTHONPATH=os.path.join(
                        BASE_DIR, "src")), prefs), busy=busy,
                        files=batch_plan.models(desc, lambda k: pref_path(prefs, k)), margin_gb=prefs.get("vram_margin_gb"),
                        cache_epoch=cache_epoch)
                    if bn:
                        st["notes"]["BATCH_SIZE"] = bn
                    st["pending"] = st.get("pending") or bpend
                    if str(vals.get("BATCH_SIZE") or "").strip().lower() == "auto":   # Auto: what it does on this card
                        st["notes"]["BATCH_SIZE"] = launch.batch_auto_note(
                            desc, vals.get("DATASET_MEGAPIXELS") or 1.0, _card_total_gb(prefs))
                if desc.key == "krea2" and desc.batch_training and "BATCH_SIZE" not in st["disabled"] and str(vals.get("BATCH_SIZE") or "").strip().lower() == "auto":
                    st["notes"]["BATCH_SIZE"] = launch.batch_auto_note(
                        desc, vals.get("DATASET_MEGAPIXELS") or 1.0, _card_total_gb(prefs))
                if st["kind"] == "finetune" and desc.finetune:      # the fine-tune card's plan line (the desktop's)
                    from fizgig.web import ft_plan
                    st["notes"]["FAMILY_FT_ROTATIONS"], ft_pending = ft_plan.line(
                        desc, vals, pref_path(prefs, desc.pref_for("dit")),
                        result=st["vram_plan"])
                    st["pending"] = st.get("pending") or ft_pending
                return self.json(st)
            if path == "/api/captions/write_all":     # Edit / Slider pairs: one line as every photo's caption
                return self.json(write_all_captions(str(b.get("text") or "").strip(), str(b.get("folder") or ""),
                                                    str(b.get("ext") or ".txt").strip() or ".txt",
                                                    bool(b.get("overwrite"))))
            if path == "/api/preset/save":            # Save preset: the desktop's format and folder
                desc = _preset_family(b.get("family", ""))
                name = str(b.get("name") or "").strip()
                if desc is None:
                    return self.json({"error": "unknown family"}, 400)
                if not name or any(c in name for c in '<>:"/\\|?*'):
                    return self.json({"error": 'A preset name can\'t be empty or hold < > : " / \\ | ? *'}, 400)
                d = os.path.join(PRESETS_DIR, desc.gui_label)
                path_ = os.path.join(d, name + ".json")
                if os.path.exists(path_) and not b.get("overwrite"):
                    return self.json({"exists": True})
                os.makedirs(d, exist_ok=True)
                vals = b.get("values") or {}
                user_data.write_json(path_, form.to_preset(desc, vals) if desc is not _RefModPresets else
                                     {k: v for k, v in vals.items() if not str(k).startswith("__") and k != "H3_TRAIN_BASE"},
                                     indent=4)
                return self.json({"ok": True, "user": user_presets(desc)})
            if path in ("/api/prompt_set", "/api/prompt_set/save", "/api/prompt_set/delete"):
                try:
                    p = prompt_set_path(b.get("name"))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                if path == "/api/prompt_set/save":
                    lines = [ln.rstrip() for ln in str(b.get("prompts") or "").splitlines()]
                    if not any(lines):
                        return self.json({"error": "Type a prompt first."}, 400)
                    if os.path.exists(p) and not b.get("overwrite"):
                        return self.json({"exists": True})
                    os.makedirs(PROMPT_SETS_DIR, exist_ok=True)
                    with open(p, "w", encoding="utf-8") as f:
                        f.write("\n".join(ln for ln in lines if ln.strip()) + "\n")
                elif path == "/api/prompt_set/delete":
                    if os.path.isfile(p):
                        os.remove(p)
                else:
                    try:
                        with open(p, encoding="utf-8") as f:
                            return self.json({"prompts": "\n".join(ln.rstrip() for ln in f.read().splitlines()
                                                                   if ln.strip())})
                    except OSError:
                        return self.json({"error": "That set's file can't be read."}, 400)
                return self.json({"ok": True, "sets": prompt_sets()})
            if path == "/api/preset":
                desc = _preset_family(b.get("family", ""))
                preset = dict(desc.presets or ()).get(b.get("name")) if desc else None
                if preset is None and desc is not None and b.get("name") in user_presets(desc):
                    try:                             # one you saved, in either app
                        preset = user_data.read_json(os.path.join(PRESETS_DIR, desc.gui_label, b["name"] + ".json"))
                        if preset is None:
                            raise ValueError("Invalid preset")
                    except (OSError, ValueError):
                        return self.json({"error": "That preset's file can't be read."}, 400)
                if preset is None:
                    return self.json({"error": "unknown preset"}, 400)
                if desc is _RefModPresets:
                    return self.json({"values": form.refmod_preset(b.get("values") or {}, preset)})
                return self.json({"values": form.apply_preset(desc, b.get("values") or {}, preset)})
            if path == "/api/mkdir":                     # the folder picker's New folder
                parent, name = str(b.get("parent") or ""), str(b.get("name") or "").strip()
                if not os.path.isdir(parent):
                    return self.json({"error": "That folder isn't there any more."}, 400)
                name = _upload_name(_tidy_upload_name(name), "Folder name")
                new = os.path.join(parent, name)
                if os.path.exists(new):
                    return self.json({"error": f"{name} is already there."}, 400)
                os.makedirs(new)
                return self.json({"ok": True, "path": new})
            if path in ("/api/queue/add", "/api/queue/update"):   # Add to queue (or a queued run edited): checked
                fam, vals, folder = b.get("family", ""), b.get("values") or {}, b.get("image_folder") or ""  # like Start
                editing = str(b.get("id") or "") if path == "/api/queue/update" else ""
                existing = webqueue.get(editing) if editing else None
                if existing and existing.get("pilot"):
                    return self.json({"error": "FaPS queue settings are fixed across the comparison."}, 400)
                if path == "/api/queue/update" and existing is None:
                    return self.json({"error": "That run has left the queue (it started, or was removed) - add "
                                               "this as a new one instead."}, 400)
                from fizgig.krea2.refined_int4_archive import pin_launch, PIN_KEY, preserve_edit_pin
                was = (existing or {}).get("values") or {}
                if not editing:
                    vals = _draft_values(vals)
                    if _fresh_precision(fam, vals):
                        vals["__legacy_nf4_migrated"] = True
                rec = history.get(was["__continue"]) if was.get("__continue") else None
                vals = {**vals, "__continue": was["__continue"]} if was.get("__continue") else {
                    k: v for k, v in vals.items() if k != "__continue"}
                try:
                    vals = preserve_edit_pin(fam, vals, was, history_values=(rec or {}).get("values"))
                except ValueError as exc:
                    return self.json({"error": str(exc)}, 400)
                vals = _gate_experimental_rehearsal(fam, vals, load_prefs())
                desc, inputs, plan = _plan(fam, vals, folder)
                if plan.problems:
                    return self.json({"problems": plan.problems})
                if fam == "krea2":
                    vals = pin_launch(vals, inputs.get("models") or {}, allow_download=bool(inputs.get("refined_on_demand")))
                out_dir, lora = inputs["LORA_OUTPUT_DIR"], inputs["LORA_NAME"]
                was_cont = bool(editing and ((webqueue.get(editing) or {}).get("values") or {}).get("__continue"))
                taken = "" if was_cont else name_taken(vals, inputs)
                if taken:
                    return self.json({"problems": [taken]})
                n = webqueue.clashes(out_dir, lora, skip=editing)
                with _lock:
                    live_clash = (_run["proc"] is not None and _run["proc"].poll() is None
                                  and os.path.normcase(os.path.abspath(_run["output_dir"] or "")) ==
                                  os.path.normcase(os.path.abspath(out_dir)) and _run["lora"].lower() == lora.lower())
                if n or live_clash:
                    return self.json({"error": f"Run {n} in the queue already saves as {lora} in that folder - give this "
                                      "one another LoRA name, or they'd overwrite each other's files." if n else
                                      f"The run going now saves as {lora} in that folder - give this one another LoRA "
                                      "name."}, 400)
                if editing:
                    was = (webqueue.get(editing) or {}).get("values") or {}
                    if was.get("__continue"):            # a queued Continue stays one: on from the same run's save
                        rec = history.get(was["__continue"])
                        pt = _continue_point(rec)
                        if pt is None:
                            return self.json({"error": "That run's saved state isn't there any more, so it can't "
                                                       "continue. Remove it from the queue."}, 400)
                        if (fam != rec.get("family") or lora.lower() != str(rec.get("lora") or "").lower()
                                or os.path.normcase(os.path.abspath(out_dir)) !=
                                os.path.normcase(os.path.abspath(rec.get("output_dir") or "."))):
                            return self.json({"error": "This queued run continues " + str(rec.get("lora")) + ": keep "
                                              "its model, LoRA name and output folder. For a new run, use Add to "
                                              "queue instead."}, 400)
                        try:
                            to = int(str((total_epochs(vals) if pt["kind"] == "state" else vals.get(pt["key"])) or "0").strip())
                        except ValueError:
                            to = 0
                        if pt["kind"] == "state" and to <= pt["done"]:
                            return self.json({"error": f"It's saved at epoch {pt['done']}: set Max Train Epochs above "
                                                       f"{pt['done']} for it to train on."}, 400)
                        saved_pin = (rec.get("values") or {}).get(PIN_KEY)
                        if saved_pin is not None and vals.get(PIN_KEY) != saved_pin:
                            return self.json({"error": "Keep the continued run's pinned Refined INT4 base."}, 400)
                        vals = {**vals, "__continue": was["__continue"]}
                    if not webqueue.update(editing, fam, vals, folder, lora, out_dir):
                        return self.json({"error": "That run has left the queue - add this as a new one instead."},
                                         400)
                    ids = [i["id"] for i in webqueue.status()["items"]]
                    return self.json({"ok": True, "id": editing, "position": ids.index(editing) + 1
                                      if editing in ids else 0})
                item = webqueue.add(fam, vals, folder, lora, out_dir)
                with _lock:
                    idle = not (_run["proc"] is not None and _run["proc"].poll() is None) and \
                        _run["state"] not in ("starting", "running")
                if idle and not webqueue.status()["held"]:
                    webqueue.start_next(_queue_starter)          # nothing running: it starts now (or waits, saying why)
                return self.json({"ok": True, "id": item["id"], "position": len(webqueue.status()["items"])})
            if path == "/api/runs/notes":
                history.set_notes(str(b.get("id") or ""), str(b.get("text") or ""))
                return self.json({"ok": True})
            if path == "/api/startup":                  # the start-up question's answer
                r = startup_choice(str(b.get("choice") or ""))
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/queue/remove":
                webqueue.remove(str(b.get("id") or ""))
                return self.json({"ok": True})
            if path == "/api/queue/move":
                webqueue.move(str(b.get("id") or ""), -1 if int(b.get("delta") or 0) < 0 else 1)
                return self.json({"ok": True})
            if path in ("/api/start", "/api/resume", "/api/queue/start", "/api/queue/faps"):
                from fizgig.web import helpers as _helpers
                if _helpers.move_busy():                # a run of this computer's is moving
                    return self.json({"error": _helpers.move_busy()}, 400)
            if path == "/api/queue/faps":
                try:
                    return self.json(_start_patch_queue(b))
                except (OSError, ValueError) as exc:
                    return self.json({"error": str(exc)}, 400)
            if path == "/api/queue/start":
                with _lock:
                    paused = _run["state"] == "paused"
                if paused:                              # as the desktop's Start next now: it would leave the run
                    return self.json({"error": "A run is paused. Resume it (the queue carries on after it finishes), "
                                               "or press Stop paused run to set it aside."}, 400)
                webqueue.release(_queue_starter)
                return self.json({"ok": True})
            if path == "/api/queue/hold":
                webqueue.hold("Held by you. Press Start queue to carry on.")
                return self.json({"ok": True})
            if path == "/api/runs/delete":              # Delete run: asks first (confirm false = what it'd delete)
                r = delete_run(str(b.get("id") or ""), confirm=bool(b.get("confirm")))
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/runs/purge":               # Purge older than X days: preview first, then the purge
                r = purge_runs(b.get("days"), delete_data=bool(b.get("data")),
                               include_paused=bool(b.get("paused")), confirm=bool(b.get("confirm")),
                               ids=b.get("ids") if isinstance(b.get("ids"), list) else None)
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/runs/continue":            # Continue: on from the run's newest save
                from fizgig.web import helpers as _helpers
                if _helpers.move_busy():                # a run of this computer's is moving
                    return self.json({"error": _helpers.move_busy()}, 400)
                r = _continue_run(str(b.get("id") or ""), str(b.get("more") or ""))
                return self.json(r, 400 if r.get("error") and not r.get("need") else 200)
            if path == "/api/runs/settings":            # Start again with these settings
                r = _run_form(history.get(str(b.get("id") or "")))
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/plan":
                vals = _draft_values(b.get("values"))
                migrated_precision = _fresh_precision(b.get("family", ""), vals)
                desc, inputs, plan = _plan(b.get("family", ""), vals, b.get("image_folder") or "")
                taken = name_taken(vals, inputs) if desc is not None and not plan.problems else ""
                if taken:
                    plan.problems.append(taken)
                warn = list(getattr(plan, "warnings", ()))
                if migrated_precision:
                    from fizgig.krea2.refined_int4_archive import LEGACY_NF4_NOTICE
                    warn.append(LEGACY_NF4_NOTICE)
                if desc is not None and isinstance(inputs, dict) and not launch.holdout_on(inputs) and inputs.get("VALIDATION_LOSS") \
                        and str(inputs.get("VALIDATION_LOSS")).lower() not in ("false", "0", "off"):
                    w = launch.stale_validation_picks(desc, inputs)
                    warn += [w] if w else []
                if desc is not None and isinstance(inputs, dict):
                    w = launch.stale_likeness_picks(desc, inputs)
                    warn += [w] if w else []
                if desc is not None and not plan.problems:
                    warn += launch.start_checks(desc, inputs, b.get("image_folder") or "")
                return self.json({"problems": plan.problems, "warnings": warn, "stages": [{"name": s.name, "cmd": s.cmd}
                                                                         for s in plan.stages],
                                  "dataset_toml": plan.dataset_toml})
            if path == "/api/start":
                # Start is always a fresh launch, even when copying an old run.
                # _start_one pins the newly validated selection; internal queue
                # and resume calls retain their original server-owned pins.
                fam, vals, folder = b.get("family", ""), _draft_values(b.get("values")), b.get("image_folder") or ""
                vals = _gate_experimental_rehearsal(fam, vals, load_prefs())
                migrated_precision = _fresh_precision(fam, vals)
                _d0, _in0, _p0 = _plan(fam, vals, folder)
                taken = name_taken(vals, _in0) if _d0 is not None else ""
                if taken:                        # a name already used in that output folder: never a second run of it
                    return self.json({"problems": [taken]})
                if not b.get("anyway"):          # the Start checks first: warnings come back, nothing starts
                    desc, inputs, plan = _d0, _in0, _p0
                    fetch = desc is not None and _only_downloads(desc, plan.problems)
                    warn = list(getattr(plan, "warnings", ())) + launch.start_checks(desc, inputs, folder) \
                        if desc is not None and (not plan.problems or fetch) else []
                    if migrated_precision and (not plan.problems or fetch):
                        from fizgig.krea2.refined_int4_archive import LEGACY_NF4_NOTICE
                        warn = [LEGACY_NF4_NOTICE, *warn]
                    if warn:
                        return self.json({"warnings": warn})
                    if fetch:
                        return self.json(_fetch_then_start(desc, fam, vals, folder, plan.problems))
                r = _start(fam, vals, folder)
                desc = get_family(fam) if r.get("problems") and fam != refmod.KEY else None
                if desc is not None and _only_downloads(desc, r["problems"]):
                    r = _fetch_then_start(desc, fam, vals, folder, r["problems"])
                return self.json(r)
            if path == "/api/resume":                    # as the desktop's Resume Training
                with _lock:
                    last = {k: _run.get(k) for k in ("state", "family", "values", "image_folder", "resume",
                                                     "resume_mode")}
                if last["state"] != "paused" or not last["resume"]:
                    return self.json({"error": "No paused run to resume."}, 400)
                last["values"] = dict(last["values"] or {})
                vesper_resume = _vesper_values(last["values"])
                samples = b.get("samples") if isinstance(b.get("samples"), dict) else {}
                if vesper_resume:
                    for key, value in [(k, b.get(k)) for k in _SIZE_KEYS] + [("LEARNING_RATE", samples.get("LEARNING_RATE"))]:
                        if value is None or not str(value).strip():
                            continue
                        try:
                            same = float(value) == float(last["values"].get(key))
                        except (ValueError, TypeError):
                            same = str(value) == str(last["values"].get(key))
                        if not same:
                            return self.json({"error": "Vesper-ME requires the original learning rate and dataset resolution on resume."}, 400)
                for k in _SIZE_KEYS:                     # Resume at the size the form has now: caches again first
                    if str(b.get(k) or "").strip():
                        last["values"][k] = str(b[k]).strip()
                samples = b.get("samples") if isinstance(b.get("samples"), dict) else {}
                for k in _RESUME_SAMPLE_KEYS:            # the previews as the Samples tab has them now
                    if k in samples and samples[k] is not None and str(samples[k]).strip() != "":
                        last["values"][k] = samples[k]
                if last["resume_mode"] == "ft":
                    if not os.path.isfile(last["resume"]):
                        return self.json({"error": "The paused fine-tune's checkpoint isn't there any more: "
                                                   + last["resume"]}, 400)
                    v = last["values"] or {}
                    left, done, cont = launch.ft_rotations_left(last["resume"], v.get("FAMILY_FT_ROTATIONS"),
                                                                v.get("FAMILY_FT_ROTATE_EVERY"))
                    if left <= 0:
                        return self.json({"error": f"This fine-tune has already trained {done} rotation(s), and Train "
                                                   f"for is {v.get('FAMILY_FT_ROTATIONS')}: "
                                                   f"{os.path.basename(last['resume'])} is the finished model. To "
                                                   f"train it further, raise Train for and press Resume again."}, 400)
                    return self.json(_resumed(_start(last["family"], v, last["image_folder"],
                                            ft_continue={"continue": cont, "rotations": left},
                                            note=f"=== Resuming the fine-tune from {os.path.basename(last['resume'])}: "
                                                 f"{left} rotation(s) left ===")))
                if not os.path.isdir(last["resume"]):
                    return self.json({"error": "The paused run's saved state isn't there any more: "
                                               + last["resume"]}, 400)
                return self.json(_resumed(_start(last["family"], last["values"], last["image_folder"],
                                                 resume=last["resume"], note=f"=== Resuming from {last['resume']} ===")))
            if path == "/api/run/resolution_stages":
                from fizgig.krea2 import resolution_staging as staging, stage_runtime
                with _lock:
                    active = _run.get("progressive_step") or {}
                    vals = _run.get("values") or {}
                    if (_run.get("family") != "krea2" or _run.get("stage") != "Training" or
                            _run.get("proc") is None or _run["proc"].poll() is not None or
                            not vals.get("RESOLUTION_STAGING") or staging.PLAN_KEY not in vals or
                            not active.get("stage")):
                        return self.json({"error": "No editable staged Krea 2 training run."}, 400)
                    if vals.get("LR_SCHEDULER", "constant") != "constant":
                        return self.json({"error": "Live edits require constant or Adaptive LR."}, 400)
                    if (_run.get("stage_edit") or {}).get("pending"):
                        return self.json({"error": "The previous edit is waiting for the next epoch."}, 400)
                    if b.get("history_id") != _run.get("history_id"):
                        return self.json({"error": "The active run changed. Reopen stage editing."}, 400)
                    try:
                        new_vals = {**vals, staging.PLAN_KEY: b["rows"]}
                        old_rows, new_rows = staging.explicit_rows(vals), staging.explicit_rows(new_vals)
                        n = int(active["stage"])
                        if old_rows[:n] != new_rows[:n]:
                            raise ValueError("Started stages cannot be edited.")
                        old, new = staging.schedule(vals), staging.schedule(new_vals)
                        staging.validate_optimizer_stages(new_vals, new, on_demand=bool(active.get("on_demand")))
                        staging.validate_rank_changes(new_vals, new)
                        from fizgig.families.krea2 import KREA2
                        staging.validate_batch_changes(KREA2, new_vals, new)
                        stage_runtime.validate_future(old, new, completed=sum(s["epochs"] for s in old[:n]),
                                                      available=None if active.get("on_demand") else active.get("available", []),
                                                      crops=bool(vals.get("DETAIL_CROPPING") or vals.get("RARE_TARGETING")))
                        request = {"id": str(time.time_ns()), "values": {
                            staging.PLAN_KEY: b["rows"], "FAMILY_EMA": vals.get("FAMILY_EMA", "0.98"),
                            "FAMILY_EMA_CPU": vals.get("FAMILY_EMA_CPU", False),
                            "NETWORK_DIM": vals.get("NETWORK_DIM", 32), "NETWORK_ALPHA": vals.get("NETWORK_ALPHA", 32),
                            "BATCH_SIZE": vals.get("BATCH_SIZE", 1),
                            "ADAPTIVE_LR": vals.get("ADAPTIVE_LR", False),
                            "MAX_GRAD_NORM": vals.get("MAX_GRAD_NORM", 1)}}
                        _write_json(os.path.join(_run["output_dir"], stage_runtime.REQUEST), request)
                        _run["stage_edit"] = {"id": request["id"], "pending": True}
                    except (KeyError, TypeError, ValueError, OSError) as exc:
                        return self.json({"error": str(exc)}, 400)
                return self.json({"ok": True, "pending": True})
            if path == "/api/run/slider_prompts":    # a prompt slider's new ends, taken at its next epoch boundary
                with _lock:
                    running = _run["proc"] is not None and _run["proc"].poll() is None
                    run = {k: _run.get(k) for k in ("family", "values", "output_dir", "history_id")}
                if not running or not _prompt_slider_run(run):
                    return self.json({"error": "No prompt slider is training right now."}, 400)
                new = {k: str(b.get(k) or "").strip() for k in ("base", "pos", "neg")}
                try:
                    g = float(str(b.get("guidance") or "").strip())
                except ValueError:
                    g = 0.0
                if not all(new.values()):
                    return self.json({"error": "Fill in all three: what the picture is, and what each end adds."}, 400)
                if g <= 0:
                    return self.json({"error": "Push strength must be a number above 0."}, 400)
                anchors = [a.strip() for a in str(b.get("anchors") or "").splitlines() if a.strip()]
                _write_json(os.path.join(run["output_dir"], SLIDER_LIVE), {**new, "guidance": g, "anchors": anchors})
                changes = {_SLIDER_LIVE_KEYS[k]: v for k, v in {**new, "guidance": f"{g:g}",
                                                                 "anchors": "\n".join(anchors)}.items()}
                with _lock:                              # a Pause and Resume, or Start again, keeps them
                    if isinstance(_run.get("values"), dict):
                        _run["values"].update(changes)
                if run.get("history_id"):
                    history.set_values(run["history_id"], changes)
                return self.json({"ok": True})
            if path == "/api/run/sample_override":   # the Samples tab's live previews: the run going now's override
                with _lock:
                    out = _run["output_dir"] if _run["proc"] is not None and _run["proc"].poll() is None else ""
                    fam = _run["family"]
                if not out:
                    return self.json({"error": "Nothing is training right now."}, 400)
                form_now = b.get("form") if isinstance(b.get("form"), dict) else {}
                if form_now:                     # the run's Samples values as changed: what a look at the run shows
                    ok_keys = {k: v for k, v in form_now.items()
                               if str(k).startswith("SAMPLE_") or k in ("FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_ON",
                                                                         "FAMILY_PREVIEW_LOOK", "__SAMPLE_LIVE")}
                    with _lock:
                        _run["values"] = {**(_run.get("values") or {}), **ok_keys}
                side = os.path.join(out, ".sample_override.json")
                prompts = [ln.strip() for ln in str(b.get("prompts") or "").splitlines() if ln.strip()]
                if not b.get("on") or not prompts:
                    try:
                        os.remove(side)
                    except OSError:
                        pass
                    return self.json({"ok": True, "on": False})
                live = {"prompts": prompts, "seed": _seed(b.get("seed"), 1234),
                        "width": _seed(b.get("width"), 1024), "height": _seed(b.get("height"), 1024)}
                for k in ("steps", "cfg", "turbo", "every", "until", "after"):   # Steps, CFG, Turbo strength and
                    # the preview cadence (until / after 0 = Then preview less often off), when given
                    try:
                        if str(b.get(k, "")).strip() != "":
                            live[k] = float(b[k]) if k in ("cfg", "turbo") else int(float(b[k]))
                    except (TypeError, ValueError):
                        pass
                desc = get_family(fam or "")
                lk = desc.preview_look() if desc is not None and "look" in b else None
                if lk is not None:      # the SFT look tick: its file's path when ticked ("" = off), at its strength
                    live["look"] = launch.look_path(desc, {"models": {lk.pref_key: pref_path(load_prefs(),
                                                                                            lk.pref_key)}}) \
                        if b.get("look") else ""
                    live["look_strength"] = desc.preview_look_strength
                ck = desc.preview_checkpoint() if desc is not None and desc.train_preview_checkpoint \
                    and "checkpoint" in b else None
                if ck:                  # the preview-model tick (Qwen's Turbo): its file when ticked, "" = off
                    path = pref_path(load_prefs(), ck[0].pref_key) if b.get("checkpoint") else ""
                    live["checkpoint"] = path if (not path or os.path.isfile(path)) else ""
                _write_json(side, live)
                return self.json({"ok": True, "on": True})
            if path == "/api/run/now":               # Sample now / Save now / Reclaim VRAM: taken after a step
                what = str(b.get("what") or "")
                if what not in ("sample", "save", "reclaim"):
                    raise ValueError("Unknown request.")
                with _lock:
                    progressive = (what == "reclaim" and _run["stage"] == "FaPS training"
                                   and _run["values"].get("FAPS_PROGRESSIVE"))
                    running = (_run["proc"] is not None and _run["proc"].poll() is None
                               and (_run["stage"] == "Training" or progressive))
                    out, fam, vals = _run["output_dir"], _run["family"], dict(_run["values"])
                if not running or not out:
                    return self.json({"error": "Nothing is training right now."}, 400)
                desc = get_family(fam)
                if desc is not None and vals and form._kind(desc, vals) == "finetune":
                    return self.json({"error": "A fine-tune saves and previews at whole rotations only."}, 400)
                open(os.path.join(out, f".{what}_now"), "w").close()
                return self.json({"ok": True})
            if path == "/api/pause":
                with _lock:
                    out, running = _run["output_dir"], _run["proc"] is not None and _run["proc"].poll() is None
                if not running:
                    return self.json({"error": "Nothing is running."}, 400)
                if _run.get("patch_pilot"):
                    return self.json({"error": "Use Stop for a FaPS pilot or hold the queue between runs."}, 400)
                if _run.get("family") == refmod.KEY:
                    return self.json({"error": "A RefMod can't pause: it is made in one go. Stop ends it."}, 400)
                with _lock:
                    again, stage = _run["pause"], _run["stage"]
                    fam, vals, saving = _run["family"], dict(_run["values"]), _run["save_stop"]
                if again:                   # pressed again: Save & stop - a restore point now, then the run stops
                    return self.json(_save_stop(out, stage, fam, vals, saving))
                with open(os.path.join(out, ".pause_requested"), "w", encoding="utf-8") as f:
                    f.write("pause\n")
                with _lock:
                    _run["pause"] = True
                _d = get_family(fam)
                _ft = _d is not None and vals and form._kind(_d, vals) == "finetune"
                append_log("\n⏸ Pause requested: the run stops cleanly at the end of this epoch."
                           + ("" if _ft or _vesper_values(vals) else " Press Save & stop to stop sooner, after the current step, with a "
                                             "restore point.") + "\n")
                return self.json({"ok": True})
            if path == "/api/fetch":
                _start_fetch(b.get("family", ""), b.get("token", ""), bool(b.get("optional")),
                             b.get("choices") if isinstance(b.get("choices"), dict) else None,
                             refined=b.get("refined") is True)
                return self.json({"ok": True})
            if path == "/api/fetch/cancel":
                return self.json({"ok": _cancel_fetch()})
            if path == "/api/stop":
                return self.json({"ok": _stop() or _stop_paused()})
            if path == "/api/logout":                     # this device: its login cookie goes
                return self.json({"ok": True}, extra=[("Set-Cookie", "fizgig_session=; Path=/; Max-Age=0; HttpOnly; "
                                                                     "SameSite=Strict")])
            if path == "/api/logout_all":                 # every device: a new key makes every login stale
                _SESSION_KEY[0] = secrets.token_urlsafe(32)
                update_prefs({"web_session_key": _SESSION_KEY[0]})
                return self.json({"ok": True})
            if path == "/api/prefs":
                # the workbench's render choice per model that offers it (description.workbench_render_choice)
                render_keys = {f"workbench_render_{d.key}" for d in training_families()
                               if getattr(d, "workbench_render_choice", False)}
                # Studio's own pick of a Samples-tab choice it also offers (FamilyOption.studio): one of its labels
                studio_keys = {f"studio_opt_{o.key}": set(o.choice_labels()) for d in training_families()
                               for o in d.options if getattr(o, "studio", False)}
                allowed = {k for d in training_families() for k in form.model_keys(d)} | set(SETTING_PREFS) | {
                    "input_dataset_dir", "welcome_v8_hidden", "sysmem_tip_hidden", "qt_disable_gpu",
                    captions.SECONDARY_PREF} | render_keys | set(studio_keys)
                ch = b.get("changes") or {}
                ch = {k: v for k, v in ch.items() if (k not in render_keys or v in ("checkpoint", "samples"))
                      and (k not in studio_keys or v in studio_keys[k])}
                if b.get("reset"):                      # Reset to defaults: the settings, never the model files
                    ch = {**{k: "" for k in SETTING_PREFS}, **{k: v for k, v in PREF_DEFAULTS.items()
                                                                  if k in SETTING_PREFS}}
                if "inference_int8" in ch:
                    ch["inference_int8"] = "1" if ch["inference_int8"] in (True, "1", 1) else "0"
                for k in ("lan_discovery", "update_check", "qt_disable_gpu", "inference_sageattention", "blur_nsfw_samples", "experimental_high_res_rehearsal"):
                    if k in ch:
                        ch[k] = "1" if ch[k] in (True, "1", 1) else "0"
                ch = launch.clean_reclaim_prefs(ch)     # Training memory: "1"/"0", numbers above 0, blank = default
                upd = {k: str(v) for k, v in ch.items() if k in allowed}
                if "cuda_device" in ch:
                    v = str(ch["cuda_device"] or "").strip()
                    if v and v not in {g["uuid"] for g in list_gpus()} | {str(g["index"]) for g in list_gpus()}:
                        raise ValueError("That GPU isn't in this machine.")
                    upd["cuda_device"] = v
                if "runpod_stop_when_done" in ch:
                    upd["runpod_stop_when_done"] = "1" if ch["runpod_stop_when_done"] in (True, "1", 1) else "0"
                if "runpod_api_key" in ch:
                    upd["runpod_api_key"] = str(ch["runpod_api_key"] or "").strip()
                if "launch_mode" in ch:
                    if ch["launch_mode"] not in ("desktop", "browser", "headless"):
                        raise ValueError("Invalid launch mode.")
                    upd["launch_mode"] = ch["launch_mode"]
                if "web_port" in ch:
                    port = int(ch["web_port"])
                    if not 1024 <= port <= 65535:
                        raise ValueError("The port must be between 1024 and 65535.")
                    upd["web_port"] = str(port)
                update_prefs(upd)
                if "lan_discovery" in upd:              # Preferences > Network: answering other computers, now
                    from fizgig.web import lan
                    if upd["lan_discovery"] == "0":
                        lan.stop()
                    elif _LAN_PORT[0]:
                        _lan_announce(_LAN_PORT[0])
                return self.json({"ok": True})
            if path == "/api/state":
                one = b.get("model_values")
                changes = {k: v for k, v in b.items() if k in ("family", "image_folder", "tab", "captions", "prep")}
                model_change = isinstance(one, dict) and one.get("family") and isinstance(one.get("values"), dict)
                if model_change or changes:
                    # Commit the entire autosave together: no partial state or
                    # extra backup rotation between model settings and its folder.
                    with _lock:
                        st = load_state()
                        if model_change:
                            vals = st.get("values") if isinstance(st.get("values"), dict) else {}
                            vals[str(one["family"])] = _draft_values(one["values"])
                            st["values"] = vals
                        st.update(changes)
                        _write_json(STATE_FILE, st)
                if isinstance(b.get("image_folder"), str) and b["image_folder"].strip():
                    update_last_used({"image_folder": b["image_folder"].strip()})     # the desktop shows it too
                    remember_folder(b["image_folder"])
                return self.json({"ok": True})
            if path == "/api/trigger":
                set_folder_trigger(str(b.get("folder") or ""), str(b.get("word") or ""))
                return self.json({"ok": True})
            if path == "/api/captioners/download":    # one captioner's files now, rather than on first use
                return self.json(captions.download_captioner(str(b.get("key") or ""), load_prefs()))
            if path == "/api/captions/ai":
                prefs, folder, clips, photos, _ = _caption_args(b)
                cap = captioner_for(prefs)
                model = str(b.get("model") or "")
                _caption_gpu_check(captions.need_gb(model))
                only = captions.selected_media(folder, b.get("only"))
                return self.json(captions.ai_captions(
                    prefs, cap if cap and os.path.isfile(cap) else "", folder, model, str(b.get("task") or ""),
                    str(b.get("instruction") or ""), int(b.get("max_tokens") or 120), str(b.get("trigger") or ""),
                    bool(b.get("overwrite")), clips, only=only, photos=photos,
                    ext=captions.caption_ext(b.get("ext")), tags=b.get("tags"),
                    threshold=float(b.get("threshold") or 0.35),
                    leave_out=str(b.get("leave_out") or ""), underscores=bool(b.get("underscores")),
                    append=bool(b.get("append")), output_format=str(b.get("output_format") or ""),
                    system_prompt=str(b.get("system_prompt") or ""), delimiter=str(b.get("delimiter") or ","),
                    existing_formats=b.get("existing_formats"), clip_frames=b.get("clip_frames")))
            if path.startswith("/api/studio/"):
                try:
                    return self.json(_studio_post(path[len("/api/studio/"):], b))
                except (ValueError, RuntimeError) as e:
                    return self.json({"error": str(e)}, 400)
            if path.startswith("/api/refmod/"):
                try:
                    return self.json(_refmod_post(path[len("/api/refmod/"):], b))
                except (ValueError, RuntimeError, OSError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/phone_link":           # Open on your phone: the QR code's address, with a one-time pass
                if not self.password:
                    return self.json({"error": "Set a password first (Preferences > Web UI)."}, 400)
                from fizgig.web import pod_stop
                from fizgig.web.port import lan_ip
                if on_runpod():
                    pid = pod_stop.pod_id()
                    base = f"https://{pid}-8081.proxy.runpod.net/" if pid else ""
                elif on_pod():                      # a Vast.ai instance: its https tunnel, else its public address
                    ip, vp = os.environ.get("PUBLIC_IPADDR"), os.environ.get("VAST_TCP_PORT_8081")
                    web = pod_stop.tunnels().get("web", "")
                    base = web.rstrip("/") + "/" if web else f"http://{ip}:{vp}/" if ip and vp else ""
                else:
                    ip = lan_ip()
                    base = f"http://{ip}:{self.server.server_address[1]}/" if ip else ""
                if not base:
                    return self.json({"error": "This computer has no address on a network for a phone to open."}, 400)
                return self.json({"url": base + "?phone=" + _phone_pass_new(), "seconds": 30})
            if path == "/api/pod/match":            # a pod: run this computer's Fizgig (pod_version.py)
                from fizgig.web import pod_version
                return self.json(pod_version.match(b.get("commit"), str(b.get("by") or "")[:80], bool(b.get("auto"))))
            if path == "/api/pod/newest":           # a pod: back on the newest Fizgig
                from fizgig.web import pod_version
                return self.json(pod_version.newest())
            if path == "/api/restart":              # Restart now: a new password (or none) takes effect
                if on_pod():
                    return self.json({"error": "A pod's password comes from its template: restart the pod."}, 400)
                with _lock:
                    busy = _run["proc"] is not None and _run["proc"].poll() is None
                if busy:
                    return self.json({"error": "A run is going: Fizgig restarts once it's done (pause it, or "
                                               "restart after it finishes)."}, 400)
                _RESTART[0] = True
                threading.Timer(0.3, self.server.shutdown).start()
                return self.json({"ok": True})
            if path == "/api/datasets/forget":      # a folder from elsewhere off Your training data (files untouched)
                forget_folder(b.get("path"))
                return self.json({"ok": True})
            if path == "/api/prefs/password":       # the web UI's password: used from the next start
                pwd = str(b.get("password") or "").strip()
                if pwd and len(pwd) < 8:
                    return self.json({"error": f"Too short: {len(pwd)} of at least 8 characters."}, 400)
                update_prefs({"web_password": pwd})
                return self.json({"ok": True, "saved": bool(pwd)})
            if path == "/api/captions/reveal_file":
                if on_pod() or not self._local_viewer():
                    return self.json({"error": "Open File Location is available only on the local computer running Fizgig."}, 403)
                from fizgig.web.file_location import reveal_file
                try:
                    return self.json(reveal_file(b.get("path"), b.get("folder"), b.get("name")))
                except ValueError as exc:
                    return self.json({"error": str(exc)}, 400)
            if path == "/api/gizmo/open":           # Gizmo, the clip / voice / music prep app, on this computer
                if on_pod() or not self._local_viewer():
                    return self.json({"error": "Gizmo opens on the computer running Fizgig - use it there."}, 400)
                script = os.path.join(BASE_DIR, "src", "gizmo", "gizmo.pyw" if os.name == "nt" else "gizmo.py")
                if not os.path.isfile(script):
                    return self.json({"error": "Gizmo is missing from your Fizgig folder - update Fizgig."}, 400)
                err = _gizmo_start(script)
                if err:
                    return self.json({"error": err}, 400)
                return self.json({"ok": True})
            if path == "/api/lan/firewall":          # Allow on my network: Windows asks for an administrator's OK
                from fizgig.web import lan
                if not self._local_viewer():
                    return self.json({"error": "Only on the computer Fizgig runs on."}, 403)
                try:
                    return self.json(lan.firewall_allow(self.server.server_address[1], saved_port(load_prefs())))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path.startswith("/api/pods/"):        # the Pods tab: add, forget, opened, API key, start, stop
                return self.json(_pods_post(path[len("/api/pods/"):], b))
            if path == "/api/pod/keep":             # the pod's auto-stop countdown cancelled
                from fizgig.web import pod_stop
                ok = pod_stop.cancel(append_log)
                hold = min(7200, max(0, int(b.get("hold") or 0)))
                if hold:                            # a computer bringing its files home: only for so long
                    _hold_stop(hold)
                return self.json({"ok": ok})
            if path == "/api/runs/caption":         # a caption fixed from the per-image loss view
                from fizgig.web import image_loss
                run = history.get(str(b.get("id") or ""))
                if not run:
                    return self.json({"error": "No such run."}, 404)
                try:
                    return self.json(image_loss.save_caption(run, b.get("key"), b.get("caption"),
                                                             captions.caption_ext(b.get("ext"))))
                except (ValueError, OSError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/sample_pairs":        # paired likeness changed mid-run: the sidecar now, then score
                from fizgig.web import sample_pairs
                try:
                    ds = str(b.get("dataset") or "")
                    return self.json({"ok": True, "paired": sample_pairs.update(
                        str(b.get("dir") or ""), str(b.get("run") or ""), str(b.get("prompts") or ""),
                        b.get("pairs") if b.get("on") else "", ds)})
                except (ValueError, OSError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/style":               # the gallery's Style score on or off for a samples folder
                from fizgig.web import gallery_style
                try:
                    return self.json(gallery_style.switch(str(b.get("dir") or ""), str(b.get("run") or ""),
                                                          str(b.get("dataset") or ""), bool(b.get("on"))))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/stars":               # star / unstar one preview (web/stars.py)
                from fizgig.web import stars
                p = str(b.get("path") or "")
                if os.path.splitext(p)[1].lower() not in MEDIA or                         os.path.basename(os.path.dirname(os.path.abspath(p))).lower() != "sample":
                    return self.json({"error": "not a preview"}, 400)
                try:
                    return self.json({"starred": stars.toggle(p, bool(b.get("on")))})
                except (ValueError, OSError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/likeness":            # three dataset photos to score the samples against; [] clears
                from fizgig.web import gallery_likeness
                if b.get("paired") and b.get("baselines"):
                    return self.json({"error": "Face likeness is off while Paired likeness is on (Samples tab)."}, 400)
                try:
                    return self.json({"ok": True, "msg": gallery_likeness.start(
                        str(b.get("dir") or ""), str(b.get("run") or ""), str(b.get("dataset") or ""),
                        b.get("baselines") or [])})
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/prep/tagger_fetch":    # a Trim tags tagger (WD 1.2 GB / JTP-3 1.0 GB, once)
                from fizgig.dataset import taggers
                taggers.get(b.get("tagger")).download(user_data.MODELS_DIR)
                return self.json({"ok": True, "tagger": _tagger_info(), "taggers": _taggers_info()})
            if path == "/api/masks/watermark_fetch":
                from fizgig.dataset import watermark_install, detector_import
                import ipaddress
                token = str(b.get("token") or "")
                try:
                    if token and not ipaddress.ip_address(self.client_address[0]).is_loopback:
                        raise ValueError("Enter the API key on the Fizgig computer itself, or set CIVITAI_API_TOKEN on the host.")
                    if prep_jobs.busy() or detector_import.status()["state"] == "running":
                        raise ValueError("Wait for the current Image Prep or detector conversion job to finish.")
                    def activate(key, new):
                        with _lock:
                            p = load_prefs()
                            p["detector_off"] = [x for x in (p.get("detector_off") or []) if x != key]
                            if new:
                                p["detector_" + key] = ""  # use the newly installed default file
                            _write_json(PREFS_FILE, p)
                    return self.json({"ok": True, "fetch": watermark_install.start(token, b.get("confirmed"), activate)})
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/masks/sam_fetch":      # SAM 3.1 into the models folder (1.75 GB, once)
                from fizgig.dataset import sammask
                sammask.download(user_data.MODELS_DIR)
                return self.json({"ok": True, "sam": _sam_info()})
            if path == "/api/masks/char_fetch":     # the character finder for drawn / furry pictures (176 MB, once)
                from fizgig.dataset import charmask
                charmask.download(user_data.MODELS_DIR)
                return self.json({"ok": True, "chars": _char_info()})
            if path == "/api/masks/rmbg_fetch":     # RMBG-3.0 + Fibo 2.0's text encoder and autoencoder (once)
                from fizgig.dataset import rmbgmask
                try:
                    rmbgmask.download(user_data.MODELS_DIR, str(b.get("variant") or rmbgmask.VARIANT_DEFAULT))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                return self.json({"ok": True, "rmbg": _rmbg_info()})
            if path == "/api/masks/rmbg_preview":   # RMBG-3.0 on two random pictures, nothing written
                from fizgig.dataset import rmbgmask
                import base64
                import io
                folder = str(b.get("folder") or "")
                if not folder or not os.path.isdir(folder):
                    return self.json({"error": "Choose the training folder on the Start tab first."}, 400)
                captions.unload()
                try:
                    shots, fresh = rmbgmask.preview(folder, user_data.MODELS_DIR,
                                                    variant=str(b.get("variant") or rmbgmask.VARIANT_DEFAULT),
                                                    shown=b.get("shown") or [], kind=str(b.get("kind") or "subject"),
                                                    threshold=b.get("threshold"), grow=b.get("grow") or 0,
                                                    feather=b.get("feather") or 0,
                                                    megapixels=float(b.get("megapixels") or rmbgmask.MEGAPIXELS))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                except Exception as e:
                    logger.exception("RMBG-3.0 preview")
                    return self.json({"error": f"RMBG-3.0 couldn't run: {type(e).__name__}: {e}"}, 400)
                pics = []
                for name, pic, cover, found_by, note in shots:
                    buf = io.BytesIO()
                    pic.save(buf, "JPEG", quality=88)
                    pics.append({"name": name, "cover": round(cover, 3), "by": found_by, "note": note,
                                 "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
                from fizgig.dataset import sammask
                return self.json({"ok": True, "pictures": pics, "fresh": fresh, "of": len(sammask.pictures(folder))})
            if path == "/api/masks/stop":          # Make masks' Stop (asked twice on the page)
                return self.json(prep_jobs.stop_masks())
            if path in ("/api/masks/quick_preview", "/api/masks/make") and b.get("wm_score") is not None:
                from fizgig.dataset import detectors
                detectors.set_wm_score(b.get("wm_score"))
            if path == "/api/masks/quick_preview":  # the quick finder on two random pictures, nothing written
                import base64
                import io
                folder = str(b.get("folder") or "")
                if not folder or not os.path.isdir(folder):
                    return self.json({"error": "Choose the training folder on the Start tab first."}, 400)
                try:
                    shots, fresh = prep_jobs.wm_preview(folder, shown=b.get("shown") or [],
                                                                    overwrite=bool(b.get("overwrite")),
                                                                    trace=_sam_info()["path"] if b.get("wm_trace") else "") if b.get("wm_only") \
                        else prep_jobs.quick_preview(folder, str(b.get("kind") or "person"),
                                                     str(b.get("who") or "photo"), shown=b.get("shown") or [])
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                except Exception as e:
                    logger.exception("mask preview")
                    return self.json({"error": f"The finder couldn't run: {type(e).__name__}: {e}"}, 400)
                from fizgig.dataset import sammask
                pics = []
                for name, pic, cover, found_by, note in shots:
                    buf = io.BytesIO()
                    pic.save(buf, "JPEG", quality=88)
                    pics.append({"name": name, "cover": round(cover, 3), "by": found_by, "note": note,
                                 "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
                return self.json({"ok": True, "pictures": pics, "fresh": fresh, "of": len(sammask.pictures(folder))})
            if path == "/api/masks/edit/sam_click":  # the mask editor: the object SAM 3.1 finds where you clicked
                from fizgig.web import mask_edit
                import base64
                where = _sam_info()["path"]
                if not where:
                    return self.json({"error": "SAM 3.1 isn't here yet: choose SAM 3.1 on this card and press "
                                               "Download first."}, 400)
                captions.unload()                   # anything on the GPU frees the caption model first
                try:
                    png = mask_edit.sam_click(str(b.get("folder") or ""), str(b.get("name") or ""),
                                              float(b.get("x") or 0), float(b.get("y") or 0), where)
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                except Exception as e:
                    logger.exception("SAM click")
                    return self.json({"error": f"SAM 3.1 couldn't run: {type(e).__name__}: {e}"}, 400)
                return self.json({"ok": True, "png": "data:image/png;base64," + base64.b64encode(png).decode()})
            if path == "/api/masks/sam_preview":    # the first two pictures with their SAM masks, nothing written
                from fizgig.dataset import sammask
                import base64
                import io
                folder, where = str(b.get("folder") or ""), _sam_info()["path"]
                if not where:
                    return self.json({"error": "SAM 3.1 isn't here yet: press Download first."}, 400)
                include, exclude = sammask.split_words(b.get("include")), sammask.split_words(b.get("exclude"))
                captions.unload()
                if not include:
                    return self.json({"error": "Type what the masks should show in Mask these (e.g. person)."}, 400)
                try:
                    shots, fresh = sammask.preview(folder, include, exclude, where, shown=b.get("shown") or [],
                                                   drawn=bool(b.get("drawn")))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
                except Exception as e:
                    logger.exception("SAM preview")
                    return self.json({"error": f"SAM 3.1 couldn't run: {type(e).__name__}: {e}"}, 400)
                pics = []
                for name, pic, cover in shots:
                    buf = io.BytesIO()
                    pic.save(buf, "JPEG", quality=88)
                    pics.append({"name": name, "cover": round(cover, 3),
                                 "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
                return self.json({"ok": True, "pictures": pics, "fresh": fresh, "of": len(sammask.pictures(folder))})
            if path in ("/api/masks/edit/crop", "/api/masks/edit/remove", "/api/masks/edit/image_step",
                        "/api/masks/edit/remove_watermark", "/api/masks/edit/restore_original"):
                # the picture editor's Crop and Remove change the picture file (web/image_edit.py); each request runs
                # in its own server thread, so a slow Remove doesn't hold up the page. Undo/redo: an image step's id
                from fizgig.web import image_edit, caption_review
                folder, name = str(b.get("folder") or ""), str(b.get("name") or "")
                if path != "/api/masks/edit/image_step" and (not folder or not os.path.isdir(folder)):
                    return self.json({"error": "Choose the training folder on the Start tab first."}, 400)
                try:
                    if path != "/api/masks/edit/image_step":
                        if caption_review.is_locked(folder, name):
                            raise ValueError("This picture is reviewed and locked. Unlock it in Caption Studio first.")
                    if path == "/api/masks/edit/crop":
                        result = image_edit.crop(folder, name, [b.get(k) for k in ("left", "top", "right", "bottom")])
                        result["queued"] = _notify_image_change(folder, name, "updated")
                        return self.json(result)
                    if path == "/api/masks/edit/remove":
                        # LaMa stays on the CPU while a run holds the GPU
                        result = image_edit.remove(folder, name, str(b.get("png") or ""),
                                                   backup=bool(b.get("backup")), gpu=not _gpu_training())
                        result["queued"] = _notify_image_change(folder, name, "updated")
                        return self.json(result)
                    if path == "/api/masks/edit/remove_watermark":
                        result = image_edit.remove_watermark(folder, name, b.get("pad"), gpu=not _gpu_training())
                        result["queued"] = _notify_image_change(folder, name, "updated")
                        return self.json(result)
                    if path == "/api/masks/edit/restore_original":
                        result = image_edit.restore_original(folder, name)
                        result["queued"] = _notify_image_change(folder, name, "updated")
                        return self.json(result)
                    with caption_review._lock:
                        for source in image_edit.step_targets(b.get("step")):
                            if os.path.splitext(source)[1].lower() in _IMAGES and caption_review.is_locked(
                                    os.path.dirname(source), os.path.basename(source)):
                                raise ValueError("Reviewed picture is locked. Unlock it before image undo/redo.")
                        result = image_edit.step(b.get("step"), "redo" if b.get("redo") else "undo")
                    for source in result.pop("changed_images", []):
                        _notify_image_change(os.path.dirname(source), os.path.basename(source), "updated")
                    return self.json(result)
                except image_edit.LamaUnavailable as e:   # nothing was changed; the page shows it, the log keeps it
                    logger.error("Remove: %s", e)
                    return self.json({"error": str(e), "lama": True}, 400)
                except (ValueError, TypeError) as e:
                    return self.json({"error": str(e)}, 400)
                except Exception as e:
                    logger.exception("picture editor")
                    return self.json({"error": f"Couldn't change the picture: {type(e).__name__}: {e}"}, 400)
            if path == "/api/masks/edit/watermark_save":  # Remove's red edits kept as the watermark mask; allowed
                from fizgig.web import image_edit     # while training (training never reads watermarks/)
                folder, name = str(b.get("folder") or ""), str(b.get("name") or "")
                if not folder or not os.path.isdir(folder):
                    return self.json({"error": "Choose the training folder on the Start tab first."}, 400)
                try:
                    from fizgig.web import caption_review
                    if caption_review.is_locked(folder, name):
                        raise ValueError("This picture is reviewed and locked. Unlock it in Caption Studio first.")
                    return self.json(image_edit.save_watermark_edit(folder, name, str(b.get("add") or ""),
                                                                    str(b.get("erase") or ""), b.get("pad")))
                except (ValueError, TypeError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/masks/edit/save":  # allowed while training: written atomically, a running run reads it
                from fizgig.web import mask_edit  # the next time that picture comes up (masks.load_mask checks mtime)
                try:
                    from fizgig.web import caption_review
                    folder, name = str(b.get("folder") or ""), str(b.get("name") or "")
                    if caption_review.is_locked(folder, name):
                        raise ValueError("This picture is reviewed and locked. Unlock it in Caption Studio first.")
                    return self.json(mask_edit.save(folder, name,
                                                    str(b.get("png") or "")))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path in ("/api/prep/run", "/api/prep/training_crops", "/api/look/scan", "/api/look/move", "/api/masks/make"):
                folder = str(b.get("folder") or "")
                norm = lambda p: os.path.normcase(os.path.abspath(p or "."))
                with _lock:
                    training_here = (_run["proc"] is not None and _run["proc"].poll() is None
                                     and norm(_run.get("image_folder")) == norm(folder))
                if training_here:
                    return self.json({"error": "A run is training on this folder now. Wait for it to finish, or "
                                               "stop it first."}, 400)
                try:
                    if path == "/api/prep/training_crops":
                        from fizgig.dataset.crop_recaption import select_model
                        with _lock:
                            running = (_run["proc"] is not None and _run["proc"].poll() is None
                                       or _run["state"] in ("starting", "running", "pausing"))
                        if running:
                            raise ValueError("Finish or stop training before generating reviewed crops.")
                        if captions.status()["state"] in ("loading", "running", "translating"):
                            raise ValueError("Finish the active captioning job before preparing crops.")
                        captions.unload()
                        cap = captioner_for(load_prefs())
                        model = select_model(recaption_with(cap if cap and os.path.isfile(cap) else ""), cap)
                        return self.json(prep_jobs.start_training_crops(folder, b, model))
                    if path == "/api/prep/run":
                        return self.json(prep_jobs.start(folder, str(b.get("mode") or ""), b.get("mp") or 1.0,
                                                         str(b.get("face") or "Largest Face"),
                                                         b.get("padding") or 20, bool(b.get("replace")),
                                                         str(b.get("find") or ""), b.get("captions"),
                                                         b.get("fitAll") is not False,    # on unless turned off
                                                         bool(b.get("separate")), bool(b.get("crops_only")),
                                                         _min_face(b.get("min_face"))))
                    if path == "/api/look/scan":
                        captions.unload()
                        return self.json(prep_jobs.look_scan(folder, b.get("baselines") or []))
                    if path == "/api/masks/make":
                        captions.unload()
                        sam = None
                        if b.get("sam") and not b.get("wm_only"):
                            from fizgig.dataset import sammask
                            sam = {"path": _sam_info()["path"], "include": sammask.split_words(b.get("include")),
                                   "exclude": sammask.split_words(b.get("exclude")), "drawn": bool(b.get("drawn"))}
                        rmbg = None
                        if b.get("rmbg") and not b.get("wm_only"):
                            rmbg = {"variant": str(b.get("variant") or "fp8"),
                                    "kind": str(b.get("rmbg_kind") or "subject"), "threshold": b.get("threshold"),
                                    "grow": b.get("grow") or 0, "feather": b.get("feather") or 0,
                                    "megapixels": b.get("megapixels") or 1.0, "refinish": bool(b.get("refinish"))}
                            sam = None
                        return self.json(prep_jobs.start_masks(folder, str(b.get("kind") or ""),
                                                               bool(b.get("subject_only")), bool(b.get("overwrite")),
                                                               sam=sam, who=str(b.get("who") or "photo"), rmbg=rmbg,
                                                               watermarks=bool(b.get("watermarks")),
                                                               wm_only=bool(b.get("wm_only")),
                                                               wm_trace=_sam_info()["path"] if b.get("wm_trace") else ""))
                    return self.json(prep_jobs.look_move(folder, b.get("paths") or [],
                                                         captions.caption_ext(b.get("ext"))))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/prep/detector_download":   # booru_yolo, when the user presses its Download button
                try:
                    from fizgig.dataset import detectors
                    p = detectors.download_booru()
                    return self.json({"path": p, **prep_jobs.face_settings()})
                except Exception as e:
                    return self.json({"error": f"Download failed: {e}"}, 400)
            if path == "/api/prep/detector_import":
                from fizgig.dataset import detector_import, watermark_install
                try:
                    # Restrict executable .pt conversion to the host's local UI.
                    host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
                    if (host not in LOCAL_HOSTS or not self._local_viewer()
                            or on_runpod() or on_vast()):
                        raise ValueError("Convert .pt files from Fizgig on the host computer. Remote browsers can use ONNX files.")
                    if prep_jobs.busy() or watermark_install.status()["state"] == "running":
                        raise ValueError("Wait for the current Image Prep or detector installation job.")
                    def register(changes):
                        with _lock:
                            p = load_prefs()
                            p.update(prep_jobs.save_face_settings(changes))
                            _write_json(PREFS_FILE, p)
                    return self.json(detector_import.start(b.get("path"), b.get("target"), register))
                except ValueError as ex:
                    return self.json({"error": str(ex)}, 400)
            if path == "/api/prep/face_settings":     # the face finder / YOLO model / look match (prefs.json face_*)
                try:
                    from fizgig.dataset import detectors
                    with _lock:
                        ch = prep_jobs.save_face_settings(b)
                        for key, path in ch.items():
                            if key.startswith("detector_") and key[9:] in detectors.MODELS and path and not detectors.usable(path):
                                raise ValueError("The selected ONNX detector could not be loaded.")
                            if key == "face_yolo_model" and path and not detectors.usable(os.path.join(BASE_DIR, path), face=True):
                                raise ValueError("The selected ONNX face model could not be loaded.")
                        if isinstance(b.get("detector_add"), dict):
                            path = detectors.resolve_model_file(b["detector_add"].get("path"))
                            if not detectors.usable(path):
                                raise ValueError("The selected ONNX detector could not be loaded.")
                        p = load_prefs()
                        p.update(ch)
                        _write_json(PREFS_FILE, p)
                    return self.json(prep_jobs.face_settings())
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/prep/test":              # Test face detection on one photo (writes nothing)
                try:
                    words, sam_path = prep_jobs.find_words(str(b.get("face") or ""), str(b.get("find") or ""))
                    if words:                          # Other…: found with the YOLO model or SAM 3.1
                        return self.json(prep_jobs.test_things(str(b.get("path") or ""), words, sam_path))
                    return self.json(prep_jobs.test_faces(str(b.get("path") or ""), str(b.get("face") or "")))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/captions/transcribe":   # the desktop's Append Transcription: a clip's speech
                _, folder, *_ = _caption_args(b)
                name = os.path.basename(str(b.get("name") or ""))
                clip = os.path.join(folder, name)
                if not (name.lower().endswith(".mp4") and os.path.isfile(clip)):
                    return self.json({"error": "That clip isn't in the training folder."}, 400)
                if os.path.splitext(name)[0].lower().endswith("_mute"):
                    return self.json({"error": "This clip is muted (_mute): it trains without its sound."}, 400)
                try:
                    p = subprocess.run([sys.executable, "-m", "fizgig.scripts.transcribe_clip", clip],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                                       timeout=900, cwd=BASE_DIR, env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                       PYTHONPATH=os.path.join(BASE_DIR, "src")),
                                       **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
                    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("{")), "")
                    r = json.loads(line) if line else {"error": (p.stderr or "Whisper didn't answer").strip()[-300:]}
                except subprocess.TimeoutExpired:
                    r = {"error": "Whisper took too long on this clip."}
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/captions/trigger_check":     # a trigger word against the model's own tokenizer
                from fizgig.families import trigger_check
                try:
                    r = trigger_check.check(str(b.get("family") or ""), str(b.get("trigger") or ""),
                                            str(b.get("cls") or ""), [str(o) for o in b.get("others") or []])
                except Exception as e:                     # the tokenizer couldn't be fetched (offline, first use)
                    r = {"error": f"Couldn't load this model's tokenizer: {e}"}
                return self.json(r, 400 if r.get("error") else 200)
            if path == "/api/captions/caption_tokens":
                from fizgig.families.trigger_check import count_caption_tokens
                try:
                    count = count_caption_tokens(str(b.get("family") or ""), b.get("caption"))
                except Exception as exc:
                    return self.json({"error": str(exc)}, 400)
                return self.json({"tokens": count})
            if path == "/api/captions/tag_tokens":
                from fizgig.families.trigger_check import count_tag_tokens
                tags = b.get("tags")
                counts = count_tag_tokens(str(b.get("family") or ""), tags)
                return self.json({"counts": counts})
            if path == "/api/captions/static":
                _, folder, clips, photos, voice = _caption_args(b)
                return self.json(captions.static_captions(folder, str(b.get("trigger") or ""),
                                                          bool(b.get("overwrite")), clips, photos, voice,
                                                          captions.caption_ext(b.get("ext"))))
            if path == "/api/captions/songs":
                _, folder, *_ = _caption_args(b)
                return self.json(captions.song_captions(folder, str(b.get("trigger") or ""),
                                                        str(b.get("words") or ""), bool(b.get("overwrite")),
                                                        captions.caption_ext(b.get("ext"))))
            if path == "/api/captions/replace":
                _, folder, *_ = _caption_args(b)
                return self.json(captions.find_replace(folder, str(b.get("find") or ""), str(b.get("replace") or ""),
                                                       bool(b.get("apply")), captions.caption_ext(b.get("ext"))))
            if path == "/api/captions/add":
                _, folder, *_ = _caption_args(b)
                return self.json(captions.add_text(folder, b.get("start"), b.get("end"), b.get("trigger"),
                                                   bool(b.get("apply")), captions.caption_ext(b.get("ext"))))
            if path == "/api/captions/translate":
                prefs, folder, *_ = _caption_args(b)
                _caption_gpu_check(1.0)
                return self.json(captions.translate(prefs, folder, bool(b.get("skip_existing")),
                                                    captions.caption_ext(b.get("ext"))))
            if path == "/api/captions/stop":
                return self.json({"ok": captions.stop()})
            if path == "/api/captions/unload":
                return self.json({"ok": captions.unload()})
            if path == "/api/captions/instruction":
                ovr = captions.instruction_override(load_prefs(), str(b.get("key") or "custom"),
                                                    str(b.get("text") or ""))
                update_prefs({"caption_qwen_instructions": ovr})
                return self.json({"ok": True})
            if path == "/api/royale/render":
                from fizgig.web import royale
                fams = {d.key: d for d in royale.families()}
                scan = royale.scan(str(b.get("folder") or "").strip())
                items = royale.pick(scan["items"], b.get("max") or "12", b.get("from"), b.get("to"))
                if not items:
                    raise ValueError("No checkpoints found - pick a folder with trained LoRAs.")
                prompt = str(b.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("Enter a prompt (include your trigger word).")
                key = royale.family_of([p for _l, p in items], fams) or str(b.get("family") or "")
                desc = fams.get(key)
                if desc is None:
                    raise ValueError("Pick a model first.")
                if _gpu_training():
                    raise ValueError("A training run is using the GPU. Royale can render when it finishes.")
                from fizgig.web import tools
                if tools.holding_gpu():
                    raise ValueError("The Profiler is rendering on the GPU - wait for it, or Stop it.")
                prefs = load_prefs()
                if desc.video_workbench:
                    kw, _status, problems = studio.plan_video(desc, prefs, pref_path)
                    kw["audio_vae_path"] = ""
                    settings = None
                else:
                    kw, settings, _status, problems = studio.plan(desc, prefs, pref_path, fast=True,
                                                                  samples=_studio_samples(desc))
                if problems:
                    raise ValueError(" ".join(problems))
                captions.unload()
                gen = studio.royale_render(desc, kw, settings, items, prompt, _seed(b.get("seed"), 42),
                                           int(b.get("width") or 512), int(b.get("height") or 512),
                                           ref=str(b.get("ref") or "") if desc.reference_kind else "",
                                           ref_strength=_ref_strength(b.get("ref_strength")),
                                           meta={"run": scan["run"], "family": desc.key, "folder": b.get("folder")})
                return self.json({"ok": True, "gen": gen, "family": desc.key, "total": len(items)})
            if path == "/api/royale/travel":        # seed / strength / prompt travel, or the comparison sheet
                from fizgig.web import royale
                mode = str(b.get("mode") or "")
                if mode not in ("seed", "strength", "prompt", "sheet"):
                    raise ValueError("Unknown travel.")
                fams = {d.key: d for d in royale.families()}
                rendered = studio.royale_rendered()
                single = str(b.get("source") or "folder") == "single"
                if single:
                    lpath = str(b.get("single") or "").strip()
                    label = os.path.splitext(os.path.basename(lpath))[0]
                elif rendered:
                    i = max(0, min(int(b.get("i") or 0), len(rendered) - 1))
                    label, lpath, epoch_png = rendered[i]
                else:
                    label, lpath = None, ""
                p = {k: b.get(k) for k in ("prompt", "seed", "width", "height", "frames")}
                if mode == "sheet":
                    prompts = [ln.strip() for ln in str(b.get("prompts") or "").splitlines()
                               if ln.strip() and not ln.strip().startswith("#")]
                    if not prompts:
                        raise ValueError("Enter at least one prompt - each line becomes a row of the sheet.")
                    sheet_mode = str(b.get("sheet_mode") or "Without / with LoRA")
                    if sheet_mode == "Every epoch":
                        folder = str(b.get("folder") or "").strip()
                        run_items = (royale.scan(folder)["items"] if not single and folder and os.path.isdir(folder)
                                     else [])
                        cols = [list(c) for c in royale.sheet_columns(
                            [[l, pth] for l, pth, _png in rendered if os.path.isfile(pth)],
                            [[l, pth] for l, pth in run_items if os.path.isfile(pth)], b.get("epochs"))]
                    else:
                        if not lpath or not os.path.isfile(lpath):
                            raise ValueError("Pick a LoRA file (Single LoRA), or render epochs and slide to the one "
                                             "you want to showcase.")
                        cols = [[None, lpath], [label, lpath]]       # column 0 renders at strength 0 (the base model)
                    total = len(prompts) * len(cols)
                    if total > 24 and not b.get("confirm"):       # the desktop's Large sheet question
                        return self.json({"confirm": f"That's {total} renders ({len(prompts)} prompts x {len(cols)} "
                                                     "columns). It will take a while."})
                    p.update(cols=cols, prompts=prompts, sheet_mode=sheet_mode, trigger=str(b.get("trigger") or ""),
                             row_labels=bool(b.get("row_labels", True)), brand=bool(b.get("brand", True)))
                    paths = [c[1] for c in cols]
                else:
                    if not lpath or not os.path.isfile(lpath):
                        raise ValueError("Pick a LoRA file (Single LoRA), or render epochs and slide to the one you "
                                         "want, then travel.")
                    paths = [lpath]
                    p["path"] = lpath
                    if mode != "prompt" and not str(b.get("prompt") or "").strip():
                        raise ValueError("Enter a prompt (include your trigger word).")
                    ref = ""
                    if mode in ("seed", "prompt"):           # the card's reference: the shown epoch, its file, Setup's
                        ref = (epoch_png if b.get("use_epoch") and not single and rendered else
                               str(b.get("ref") or "").strip() or str(b.get("setup_ref") or "").strip())
                    def num(k, d, lo, hi):           # as the desktop: a box without a number is its default
                        try:
                            return max(lo, min(hi, float(str(b.get(k)).strip())))
                        except (TypeError, ValueError):
                            return d
                    p.update(ref=ref, ref_strength=num("ref_strength", 1.0, 0, 2), ref_mp=num("ref_mp", 0.2, 0.05, 1),
                             sequential=bool(b.get("sequential")), anchor=bool(b.get("anchor")) and mode == "prompt",
                             anchor_str=num("anchor_str", 1.0, 0, 2),
                             label_disp=(f"Epoch {label}" if str(label).isdigit() else str(label)))
                    if mode == "seed":
                        p.update(seed_a=_seed(b.get("seed_a"), 42), seed_b=_seed(b.get("seed_b"), 4242),
                                 waypoints=max(2, int(b.get("waypoints") or 2)))
                        if p["seed_a"] == p["seed_b"] and p["waypoints"] <= 2:
                            raise ValueError("Start and end seed are the same - pick two different seeds, or raise "
                                             "Waypoints for a longer journey.")
                    elif mode == "strength":
                        p.update(s_start=float(b.get("s_start") or 0), s_end=float(b.get("s_end") or 1))
                        if p["s_start"] == p["s_end"]:
                            raise ValueError("Start and end strength are the same - pick two different values.")
                    else:
                        words = [str(w) for w in (b.get("words") or [])]
                        if len(words) < 2:
                            raise ValueError("Prompt travel needs at least two waypoints (pick a travel, or enter 2+ "
                                             "custom words).")
                        if not str(b.get("base") or "").strip():
                            raise ValueError("Enter a base prompt (include your trigger word, and {x} where the travel "
                                             "word goes).")
                        p.update(base=str(b["base"]).strip(), words=words, interp=str(b.get("interp") or "Linear"),
                                 drift=num("drift", 0.0, 0, 1), vary_seed=bool(b.get("vary_seed")))
                key = royale.family_of(paths, fams) or str(b.get("family") or "")
                desc = fams.get(key)
                if desc is None:
                    raise ValueError("Pick a model first.")
                if not desc.reference_strength:
                    p["sequential"] = False                  # no latent chain: each frame takes the reference itself
                if _gpu_training():
                    raise ValueError("A training run is using the GPU. Royale can render when it finishes.")
                from fizgig.web import tools
                if tools.holding_gpu():
                    raise ValueError("The Profiler is rendering on the GPU - wait for it, or Stop it.")
                prefs = load_prefs()
                if desc.video_workbench:
                    kw, _status, problems = studio.plan_video(desc, prefs, pref_path)
                    kw["audio_vae_path"] = ""
                    settings = None
                else:
                    kw, settings, _status, problems = studio.plan(desc, prefs, pref_path, fast=True,
                                                                  samples=_studio_samples(desc))
                if problems:
                    raise ValueError(" ".join(problems))
                captions.unload()
                gen = studio.travel_render(mode, desc, kw, settings, p)
                return self.json({"ok": True, "gen": gen, "family": desc.key})
            if path in ("/api/royale/travel/save", "/api/royale/travel/frame"):
                from fizgig.web import royale
                mode = str(b.get("mode") or "")
                folder = str(b.get("out_dir") or "").strip() or default_output_dir()
                run = (studio.royale_status().get("meta") or {}).get("run") or "lora"
                prefix = {"seed": "seedtravel", "strength": "strengthtravel", "prompt": "prompttravel"}.get(mode, mode)
                if mode == "sheet":
                    src = studio.travel_file("sheet")
                    if not src:
                        raise ValueError("Render the sheet first.")
                    return self.json({"path": royale.copy_png(src, folder, "fizgig_comparison.png")})
                if path.endswith("/frame"):
                    i = int(b.get("i") or 0)
                    src = studio.travel_file(mode, i)
                    if not src:
                        raise ValueError("Render the frames first.")
                    return self.json({"path": royale.copy_png(src, folder, f"{prefix}-frame{i + 1:03d}.png")})
                return self.json(royale.save_travel(studio.travel_frames(mode), folder, run, prefix,
                                                    b.get("format") or "MP4", b.get("speed") or "Normal",
                                                    bool(b.get("loop", True)), bool(b.get("tag", True)),
                                                    bool(b.get("badge", True)), str(b.get("deflicker") or "None")))
            if path == "/api/royale/cancel":
                return self.json({"ok": studio.royale_cancel()})
            if path in ("/api/royale/score", "/api/royale/export", "/api/royale/stills", "/api/royale/promote"):
                from fizgig.web import royale
                st = studio.royale_status()
                rendered = studio.royale_rendered()
                run = (st.get("meta") or {}).get("run") or "lora"
                if not rendered:
                    raise ValueError("Render some epochs first.")
                if path == "/api/royale/score":
                    return self.json(royale.score(st["gen"], rendered, [str(r) for r in b.get("refs") or []]))
                folder = str(b.get("out_dir") or "").strip() or default_output_dir()
                if path == "/api/royale/export":
                    return self.json(royale.export(rendered, folder, run, b.get("format") or "MP4",
                                                   b.get("speed") or "Normal", bool(b.get("loop", True)),
                                                   bool(b.get("ticker", True)), bool(b.get("tag", True)),
                                                   likeness_clip=bool(b.get("likeness")), gen=st["gen"]))
                if path == "/api/royale/stills":
                    return self.json({"saved": royale.save_stills(rendered, folder, run)})
                i = int(b.get("i") or 0)
                label, lpath, _png = rendered[max(0, min(i, len(rendered) - 1))]
                return self.json({"path": royale.promote(lpath, label, run, folder, str(b.get("name") or ""))})
            if path == "/api/profile/run":
                from fizgig.web import tools
                desc = next((d for d in tools.families("profiler") if d.key == b.get("family")), None)
                if desc is None:
                    raise ValueError("Pick a model first.")
                mode = str(b.get("mode") or "quick")
                prefs = load_prefs()
                job = {"family": desc.key, "lora": str(b.get("lora") or "").strip(), "mode": mode,
                       "prompt": str(b.get("prompt") or ""), "class_prompt": str(b.get("class_prompt") or ""),
                       "baselines": [str(x) for x in (b.get("baselines") or [])][:3], "size": int(b.get("size") or 768),
                       "profiles_dir": pref_path(prefs, "profiles_dir") or user_file("profiles"),
                       "plan": None, "settings": None}
                if job["baselines"] and len(job["baselines"]) != 3:
                    raise ValueError("Pick exactly 3 photos of the subject (one alone carries its own framing into every score).")
                if mode != "weights":
                    if _gpu_training():
                        raise ValueError("A training run is using the GPU. Profile when it finishes.")
                    if desc.video_workbench:
                        kw, _status, problems = studio.plan_video(desc, prefs, pref_path)
                        kw["audio_vae_path"] = ""            # the profile scores pictures (the desktop's audio=False)
                    else:
                        kw, job["settings"], _status, problems = studio.plan(desc, prefs, pref_path, fast=True,
                                                                             samples=_studio_samples(desc))
                    if problems:
                        raise ValueError(" ".join(problems))
                    job["plan"] = kw
                    studio.stop_worker()                     # Studio's model off the card first (as a training run)
                    captions.unload()
                tools.run_profile(job)
                return self.json({"ok": True})
            if path == "/api/profile/stop":
                from fizgig.web import tools
                return self.json({"ok": tools.stop("profile")})
            if path == "/api/extract/finetune":     # From a fine-tune: the LoRA a full fine-tune amounts to
                from fizgig.web import tools
                if _gpu_training():
                    raise ValueError("A training run is using the GPU. Extract can run when it finishes.")
                tools.run_finetune(str(b.get("base") or "").strip(), str(b.get("tuned") or "").strip(),
                                   str(b.get("out_dir") or "").strip() or default_output_dir(),
                                   str(b.get("name") or ""), b.get("ranks") or [], identity=bool(b.get("identity")))
                return self.json({"ok": True})
            if path == "/api/extract/run":
                from fizgig.web import tools
                desc = next((d for d in tools.families() if d.key == b.get("family")), None)
                if desc is None:
                    raise ValueError("Pick a model first.")
                name = str(b.get("name") or "").strip()
                if not name:
                    raise ValueError("Give the extraction a name.")
                if not name.lower().endswith(".safetensors"):
                    name += ".safetensors"
                folder = str(b.get("out_dir") or "").strip() or default_output_dir()
                captions.unload()                   # LoKR / LoHa sources SVD on the GPU
                out = tools.run(desc, str(b.get("source") or "").strip(), os.path.join(folder, os.path.basename(name)),
                                int(b.get("rank") or 4), str(b.get("preset") or ""), [str(x) for x in (b.get("blocks") or [])],
                                identity=bool(b.get("identity")))
                return self.json({"ok": True, "output": out})
            if path == "/api/metadata/save":         # the header rewritten, every tensor byte as it was
                from fizgig.utils.st_meta import write_metadata
                src = str(b.get("path") or "")
                dest = str(b.get("dest") or "").strip() or src
                if not src.lower().endswith(".safetensors") or not os.path.isfile(src):
                    raise ValueError("Load a .safetensors file first.")
                if not dest.lower().endswith(".safetensors"):
                    dest += ".safetensors"
                if os.path.abspath(dest) != os.path.abspath(src) and os.path.exists(dest) and not b.get("overwrite"):
                    return self.json({"exists": True})
                meta = {str(k): str(v) for k, v in (b.get("meta") or {}).items() if str(v).strip()}
                for stale in ("sshs_model_hash", "sshs_legacy_hash", "modelspec.hash_sha256"):
                    meta.pop(stale, None)                  # the hashes were of the old bytes (as the desktop's save)
                write_metadata(src, dest, meta)
                return self.json({"ok": True, "dest": dest})
            if path == "/api/metadata/thumbnail":    # a picture as the thumbnail ComfyUI shows (a data URI)
                from fizgig.training.metadata import thumbnail_data_uri
                uri = thumbnail_data_uri(str(b.get("path") or ""))
                if not uri:
                    raise ValueError("Could not read that picture.")
                return self.json({"uri": uri})
            if path == "/api/captions/duplicates/scan":
                from fizgig.web import caption_duplicates
                return self.json(caption_duplicates.start(b.get("folder"), b.get("paths")))
            if path == "/api/captions/duplicates/merge_group":
                from fizgig.web import caption_duplicates
                from fizgig.web.image_loss import queue_for_folder
                ext = captions.caption_ext(b.get("ext"))
                result = caption_duplicates.merge_group(
                    b.get("folder"), b.get("keepers"), b.get("donors"),
                    ext=ext, delimiter=b.get("delimiter", ","),
                    expected=b.get("expected"), copy_tags=b.get("copy_tags") is True,
                    apply=b.get("apply") is True)
                if result["applied"]:
                    with _lock:
                        active = dict(_run)
                        running = active.get("proc") is not None and active["proc"].poll() is None
                    run = history.get(active.get("history_id")) if running and active.get("history_id") else None
                    result["queued"] = sum(bool(queue_for_folder(os.path.dirname(p),
                        os.path.basename(p), next(x["caption"] for x in result["keepers"]
                                                  if x["keeper"] == p), ext, run))
                        for p in result["applied"])
                return self.json(result)
            if path == "/api/captions/duplicates/merge":
                from fizgig.web import caption_duplicates
                from fizgig.web.image_loss import queue_for_folder
                keeper = str(b.get("keeper") or "")
                result = caption_duplicates.merge_tags(b.get("folder"), keeper, b.get("donors"),
                    ext=captions.caption_ext(b.get("ext")),
                    delimiter=b.get("delimiter", ","), expected=b.get("expected"),
                    apply=b.get("apply") is True)
                if result["applied"]:
                    with _lock:
                        active = dict(_run)
                        running = active.get("proc") is not None and active["proc"].poll() is None
                    run = history.get(active.get("history_id")) if running and active.get("history_id") else None
                    result["queued"] = queue_for_folder(os.path.dirname(result["keeper"]),
                        os.path.basename(result["keeper"]), result["caption"],
                        captions.caption_ext(b.get("ext")), run)
                return self.json(result)
            if path == "/api/captions/review":
                from fizgig.web import caption_review
                return self.json({"reviewed": caption_review.mark(b.get("folder"), b.get("name"),
                                                                  b.get("reviewed") is True)})
            if path == "/api/captions/remove":       # out of the training set, into removed/ (never deleted)
                from fizgig.web import caption_review
                folder, name = str(b.get("folder") or ""), str(b.get("name") or "")
                if caption_review.is_locked(folder, name):
                    raise ValueError("This picture is reviewed and locked. Unlock it in Caption Studio first.")
                moved = remove_from_dataset(folder, name, captions.caption_ext(b.get("ext")))
                _notify_image_change(folder, name, "removed")
                return self.json({"moved": moved})
            if path == "/api/captions/restore_saved":
                from fizgig.web import removed_images
                folder = str(b.get("folder") or "")
                ident = str(b.get("id") or "")
                if not folder or not os.path.isdir(folder):
                    return self.json({"error": "Dataset folder not found"}, 400)
                entry = removed_images.lookup(folder, ident, captions.caption_ext(b.get("ext")))
                if entry is None:
                    return self.json({"error": "Removed picture not found"}, 404)
                restored = restore_to_dataset(folder, entry["moved"])
                for name in restored:
                    if os.path.splitext(name)[1].lower() in _IMAGES and not is_mask_file(name):
                        _notify_image_change(folder, name, "updated")
                remaining = [p[0] for p in entry["moved"] if p[0] not in restored]
                return self.json({"restored": restored, "remaining": remaining})
            if path == "/api/captions/restore":
                folder = str(b.get("folder") or "")
                restored = restore_to_dataset(folder, b.get("moved") or [])
                for name in restored:
                    if os.path.splitext(name)[1].lower() in _IMAGES and not is_mask_file(name):
                        _notify_image_change(folder, name, "updated")
                return self.json({"restored": restored})
            if path == "/api/captions/batch_edit":
                from fizgig.web import caption_batch_edit
                from fizgig.web.image_loss import queue_for_folder
                ext = captions.caption_ext(b.get("ext"))
                changed = caption_batch_edit.apply(b.get("edits"), ext)
                with _lock:
                    active = dict(_run)
                    running = active.get("proc") is not None and active["proc"].poll() is None
                run = history.get(active.get("history_id")) if running and active.get("history_id") else None
                queued = sum(bool(queue_for_folder(row["folder"], row["name"],
                    row["after"] or "", ext, run)) for row in changed)
                return self.json({"changed": len(changed), "queued": queued})
            if path == "/api/captions/save":
                folder, name, text = b.get("folder", ""), b.get("name", ""), b.get("text", "")
                stem = os.path.splitext(os.path.basename(name))[0]
                ext = captions.caption_ext(b.get("ext"))     # the Caption Extension, as every caption route reads it
                if not stem or not os.path.isdir(folder):
                    return self.json({"error": "bad folder or file"}, 400)
                from fizgig.web import caption_review
                from fizgig.web.image_loss import queue_for_folder
                from fizgig.web.image_edit import write_atomic
                filename = os.path.join(folder, stem + ext)
                with caption_review._lock:
                    if caption_review.is_locked(folder, name) or caption_review.is_caption_locked(filename):
                        raise ValueError("This caption is reviewed and locked. Unlock it in Caption Studio first.")
                    write_atomic(filename, str(text).encode("utf-8"))
                with _lock:
                    active = dict(_run)
                    running = active.get("proc") is not None and active["proc"].poll() is None
                run = history.get(active.get("history_id")) if running and active.get("history_id") else None
                queued = queue_for_folder(folder, name, text, ext, run)
                return self.json({"ok": True, "queued": queued})
        except ValueError as e:
            return self.json({"error": str(e)}, 400)
        return self.json({"error": "not found"}, 404)


def _tk_help() -> str:
    """What to install when this Python has no Tk (Gizmo is a Tkinter window)."""
    if sys.platform == "darwin":
        return "In a terminal: brew install python-tk, then click Open Gizmo again."
    if os.name == "nt":
        return "Run the Fizgig installer again (repair), then click Open Gizmo again."
    v = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (f"In a terminal: sudo apt install python3-tk (or python{v}-tk) on Ubuntu / Debian, "
            "sudo dnf install python3-tkinter on Fedora, sudo pacman -S tk on Arch. Then click Open Gizmo again.")


def _gizmo_start(script: str) -> str:
    """Start Gizmo; '' when it's opening, else what went wrong and what to do (shown under the button)."""
    exe = sys.executable
    try:
        probe = subprocess.run([exe, "-c", "import tkinter; tkinter.Tcl()"], capture_output=True, text=True,
                               timeout=60, **({"creationflags": 0x08000000} if os.name == "nt" else {}))
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"Gizmo couldn't start: {e}"
    if probe.returncode:
        return "Gizmo needs Tk, which Fizgig's Python doesn't have. " + _tk_help()
    if os.name == "nt" and os.path.basename(exe).lower() == "python.exe":
        exe = os.path.join(os.path.dirname(exe), "pythonw.exe")    # no console window beside it
    log = user_file("gizmo.log")
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen([exe, script], cwd=BASE_DIR, stdout=fh, stderr=subprocess.STDOUT,
                                **({"creationflags": 0x08000000} if os.name == "nt" else {}))
    try:                                   # a start-up failure (no display, a missing package) ends at once
        code = proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        return ""
    if code == 0:
        return ""
    try:
        lines = [ln.strip() for ln in open(log, encoding="utf-8", errors="replace") if ln.strip()]
    except OSError:
        lines = []
    last = lines[-1] if lines else f"it stopped with code {code}"
    if "display" in last.lower():
        return f"Gizmo couldn't open a window ({last}). It needs a desktop session on this computer."
    return f"Gizmo couldn't start: {last}. The full message is in {log}."


class _Server(ThreadingHTTPServer):
    # Windows' SO_REUSEADDR lets a second program bind a port another is already serving on, so a taken port would
    # look free there; only POSIX needs it (a quick restart rebinding a port still in TIME_WAIT).
    allow_reuse_address = os.name != "nt"
    daemon_threads = True
    # every request is its own connection (HTTP/1.0), and a page of thumbnails asks for dozens at once: the default
    # backlog of 5 made Windows refuse the overflow, and those pictures showed broken
    request_queue_size = 128


def _bind(host, start, walk):
    """The server on `start`, or the nearest free port above it when `walk`. Returns (server, port)."""
    last = None
    for port in range(start, min(65536, start + (PORT_WALK if walk else 1))):
        if listening(port):
            continue
        try:
            return _Server((host, port), Handler), port
        except OSError as e:
            last = e
    if walk:
        sys.exit(f"No free port from {start} to {start + PORT_WALK - 1}; set one with --port.")
    sys.exit(f"Port {start} is in use{f' ({last})' if last else ''}; pick another with --port.")


def _parent_status(psutil, pid, identity=None):
    """Only confirmed death (or PID reuse), never a transient probe error."""
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False, identity
        created = proc.create_time()
        return identity is None or identity == created, created
    except psutil.NoSuchProcess:
        return False, identity
    except Exception:
        return None, identity


def _app_run_busy():
    return (_run["proc"] is not None and _run["proc"].poll() is None
            or _run["state"] in ("starting", "running"))


def _app_background_busy():
    try:
        st = studio.status()
        return bool(_side_extras()["jobs"] or st.get("rendering") or st.get("primary_busy")
                    or st.get("frank_saving") or st.get("state") == "loading"
                    or studio.royale_status().get("state") == "rendering"
                    or studio.refmod_status().get("state") == "rendering"
                    or any(t.get("state") == "rendering" for t in studio.travel_status().values())
                    or studio.map_status().get("state") == "rendering")
    except Exception:
        return True


def _orphan_idle(now, idle_since, page_seen, work_busy, grace=180):
    if work_busy or (page_seen and now - page_seen < grace):
        return None, False
    idle_since = now if idle_since is None else idle_since
    return idle_since, now - idle_since >= grace


def _follow_parent(pid):
    """A desktop crash detaches the interface, not the original session."""
    try:
        import psutil
    except ImportError:
        return
    identity, dead, idle_since = None, False, None
    while True:
        if not dead:
            alive, identity = _parent_status(psutil, pid, identity)
            dead = alive is False
            if dead:
                print("[app] Desktop host disappeared; preserving the existing session.", flush=True)
        if dead:
            try:
                with _lock:
                    busy = _app_run_busy()
                busy = busy or bool(webqueue.status()["items"]) or _app_background_busy()
            except Exception:
                busy = True
            idle_since, finished = _orphan_idle(time.time(), idle_since, _page_seen[0], busy)
            if finished:
                try:
                    studio.stop_worker()
                except Exception:
                    pass
                # Recovery must never call the run-stop endpoint.
                os._exit(0)
        time.sleep(5)


_LAN_PORT = [0]          # the port other computers are told, when this Fizgig can be found at all (a password, not local)


def _lan_announce(port):
    """What this Fizgig tells another computer's Pods tab: its name, GPU, port, build and whether it's training."""
    from fizgig.web import lan
    mid = lan.machine_id(load_prefs(), update_prefs)
    about = about_info()

    def info():
        with _lock:
            vt = _stats["vram"][1]
            gpu = _stats["device_name"]
            busy = _run["lora"] if _run["proc"] is not None and _run["proc"].poll() is None else ""
        q = webqueue.status()
        return {"id": mid, "name": socket.gethostname(), "port": port, "gpu": gpu if vt else "",
                "vram_gb": round(vt / 2 ** 30) if vt else 0, "version": about["version"], "commit": about["commit"],
                "busy": busy, "queued": len(q["items"]), "queue_held": bool(q["held"])}
    lan.start(info)


def run_server(host, port=None, password=None, password_arg=False, open_browser=False):
    """`port` given = that port only. Otherwise the Preferences port (8081 until one is saved); when it is taken, the
    nearest free one above it, saved to Preferences so every later launch gets that same port. A pod always uses
    8081: it is the port its proxy forwards."""
    parent = os.environ.get("FIZGIG_APP_PARENT", "")
    if parent.isdigit():
        threading.Thread(target=_follow_parent, args=(int(parent),), daemon=True).start()
    Handler.password = password or None
    Handler.local_only = not password
    Handler.password_arg = password_arg
    if os.environ.pop("FIZGIG_RESTARTED", None):     # Restart now: the old server may still be letting go
        want = port or (PORT_DEFAULT if on_pod() else saved_port(load_prefs()))
        for _ in range(60):
            if not listening(want):
                break
            time.sleep(0.25)
    Handler.port_fixed = port is not None and not os.environ.get("FIZGIG_APP_KEY")   # the app window passes its saved port
    if port is not None or on_pod():
        srv, port = _bind(host, port or PORT_DEFAULT, walk=False)
    else:
        want = saved_port(load_prefs())
        srv, port = _bind(host, want, walk=True)
        if port != want:
            logger.info(f"Port {want} is in use; the web UI takes {port} and keeps it (Preferences > Web UI)")
        if str(load_prefs().get("web_port") or "") != str(port):
            update_prefs({"web_port": str(port)})
    _SRV[0] = srv
    startup_profile.mark("server.socket-bound")
    arm_startup_schema()
    # Early static serving is limited to Windows launches by the desktop app.
    early = os.name == "nt" and parent.isdigit() and bool(os.environ.get("FIZGIG_APP_KEY"))
    serving = None
    def _term(*_a):                            # a service manager's stop: end the run with it, as Ctrl+C does
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _term)
    except (ValueError, OSError):
        pass
    try:
        if early:
            srv.startup_done = threading.Event()
            srv.startup_ok = False
            serving = threading.Thread(target=srv.serve_forever, daemon=True, name="fizgig-http")
            serving.start()
        if history.close_orphans():                        # a run left "running" by a stopped or crashed server
            logger.info("A run from before was still recorded as running: it is recorded as stopped now")
            if history.last_orphan[0]:
                save_state({"interrupted": history.last_orphan[0]})
        webqueue.load()                                    # held if it holds anything: a restart never launches a run
        startup_profile.mark("server.queue-restored")
        _startup["offer"] = _startup_offer()               # the run that was cut off: the page asks what to do
        _restore_pause()                                   # a run paused before the restart can still be resumed
        startup_profile.mark("server.pause-restored")
        __import__("fizgig.web.helpers", fromlist=["x"]).ensure_home()   # pods' checkpoints still coming home
        __import__("fizgig.web.helpers", fromlist=["x"]).local_restore()  # this computer's other GPU, as a helper
        __import__("fizgig.web.helpers", fromlist=["x"]).ensure_auto()    # your RunPod pods, as helpers by themselves
        if os.environ.get("FIZGIG_PARENT_PID"):          # this is that second Fizgig: it goes when the first does
            threading.Thread(target=_follow_first, daemon=True).start()
        if str(load_prefs().get("update_check", "1")) != "0":     # Preferences > Network: Check for new releases
            __import__("fizgig.web.update_check", fromlist=["x"]).start()   # a newer release? (the About button says)
        threading.Thread(target=_poll_stats_loop, daemon=True).start()
        if os.name == "nt":
            threading.Thread(target=_poll_shared_gpu_loop, daemon=True, name="fizgig-wddm-memory").start()
        # Prepare family descriptions while the window opens. Keep discovery free of tensor imports.
        def _warm():
            try:
                warm_startup_schema(ref_dit_set=bool(pref_path(load_prefs(), "minimax_ref_dit")))
            except Exception:                      # the page's own ask says what's wrong
                pass
        threading.Thread(target=_warm, daemon=True).start()
        if password and not on_pod() and host not in ("127.0.0.1", "localhost", "::1"):
            _LAN_PORT[0] = port                    # Preferences > Network can switch the answering on and off
            if __import__("fizgig.web.lan", fromlist=["x"]).enabled(load_prefs()):
                _lan_announce(port)                # other computers' Pods tabs find this one by themselves
        shown = "localhost" if host in ("127.0.0.1", "::1") else host
        logger.info(f"Fizgig web UI on http://{shown}:{port}/" + (" (password required)" if password else ""))
        if open_browser:                           # Fizgig in browser: the page, once this is listening
            import webbrowser
            def open_when_ready():
                from fizgig.web.startup_ready import ready
                try:
                    webbrowser.open(f"http://127.0.0.1:{port}/")
                finally:
                    ready()
            threading.Timer(0.5, open_when_ready).start()
        startup_profile.mark("server.backend-ready")
        if early:
            srv.startup_ok = True
            srv.startup_done.set()
        if startup_profile.enabled():
            startup_profile.flush_async()
    except BaseException:
        startup_profile.mark("server.restore-failed")
        startup_profile.flush()
        if early:
            # Release waiters without exposing a partially restored backend.
            srv.startup_done.set()
            if serving is not None and serving.is_alive():
                srv.shutdown()
            srv.server_close()
        raise
    try:
        if serving is None:
            srv.serve_forever()
        else:
            # Keep signal handling and normal cleanup on the main thread.
            while serving.is_alive():
                serving.join(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if serving is not None and serving.is_alive():
            srv.shutdown()
            serving.join()
        _stop()
        captions.unload()
        srv.server_close()
        if _RESTART[0]:
            _respawn()
        if _SWITCH[0]:                         # a pod on another version: its start-up script starts it again
            logging.shutdown()
            os._exit(0)



def _maps_has(output_dir, lora):
    from fizgig.training import train_maps
    return train_maps.has_maps(output_dir, lora)

_RESTART = [False]
_SWITCH = [False]
_SRV = [None]
_page_seen = [0.0]                  # when a page last asked for anything (0: none yet); /api/app/busy's page_age


def shutdown_for_switch():
    """A pod switching version (pod_version.py): its helpers' workers go, then the server, then the process."""
    from fizgig.web import helpers
    helpers.shutdown()
    _SWITCH[0] = True
    if _SRV[0] is not None:
        _SRV[0].shutdown()
_held = [0.0]


def _hold_stop(seconds):
    """A computer bringing a finished run's files home holds this pod's own stop for `seconds`, asking again while it
    works; if it stops asking (asleep, restarted, logged out), the stop starts again by itself, so the pod never
    bills on for nobody."""
    first = _held[0] == 0.0
    _held[0] = time.time() + seconds

    def watch():
        from fizgig.web import helpers, pod_stop
        while time.time() < _held[0]:
            time.sleep(10)
        _held[0] = 0.0
        with _lock:
            busy = _run["proc"] is not None and _run["proc"].poll() is None
            out = _run.get("output_dir") or ""
        if not busy and not webqueue.status()["items"] and not helpers.moved_in_waiting(out):
            append_log("[pod] the computer bringing this run home stopped asking: this pod's own stop goes on.\n")
            pod_stop.maybe_start(load_prefs(), append_log)
    if first:
        threading.Thread(target=watch, daemon=True).start()


def _follow_first():
    """A second Fizgig on this computer's other GPU ends with the Fizgig that started it, or when that one asks
    (its stop file): its runs and share trainers end with it, as Ctrl+C ends them."""
    try:
        import psutil
    except ImportError:
        psutil = None
    pid, stop = int(os.environ["FIZGIG_PARENT_PID"]), user_file("stop")
    # Linux: still its child (a killed parent can linger as a zombie, so its pid alone says nothing); Windows: its pid
    alive = (lambda: os.getppid() == pid) if os.name != "nt" else (lambda: psutil is None or psutil.pid_exists(pid))
    while not os.path.exists(stop) and alive():
        time.sleep(3)
    try:
        os.remove(stop)
    except OSError:
        pass
    from fizgig.web import helpers
    helpers.shutdown()
    signal.raise_signal(signal.SIGTERM)


def _respawn():
    """Restart now: the same command again, once this one has let go of its port (the app window's key and parent
    travel in the environment, so the window stays logged in)."""
    args = [sys.executable, os.path.abspath(sys.argv[0])] + [a for a in sys.argv[1:] if a != "--open"]
    kw = {}
    if os.name == "nt":
        import ctypes
        if not ctypes.windll.kernel32.GetConsoleWindow():      # no console (the app window's): none for it either
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    subprocess.Popen(args, cwd=os.getcwd(), env=dict(os.environ, FIZGIG_RESTARTED="1"), **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fizgig's web UI")
    ap.add_argument("--web", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--host", default=None, help="Address to listen on (default: localhost; every address with a "
                                                 "password)")
    ap.add_argument("--port", type=int, default=None, help="Port to serve on (default: the one in Preferences, "
                                                            "8081 at first; a taken one moves to the next free one)")
    ap.add_argument("--open", action="store_true", help="Open the web UI in the browser once it is up (and if "
                                                         "Fizgig is running already, just open it)")
    ap.add_argument("--password", default=None, help="Login password, 8 characters or more (default: "
                                                     "FIZGIG_PASSWORD, then on a pod VNC_PASSWORD, then the one in "
                                                     "Preferences)")
    a = ap.parse_args(argv)
    if on_pod():                              # a pod kept on the version of the computer using it: that one first
        from fizgig.web import pod_version
        pod_version.boot()
    user_data.migrate()                       # Fizgig 7's loose files into user_data, before anything reads them
    _repair_model_links()
    # a pod: its VNC_PASSWORD, the remote desktop's, so one password opens both. Elsewhere VNC_PASSWORD is ignored (a
    # stray one would open the web UI to the network while Preferences says no password).
    saved = str(load_prefs().get("web_password") or "").strip()
    pwd = (a.password or os.environ.get("FIZGIG_PASSWORD")
           or ((os.environ.get("VNC_PASSWORD") or saved) if on_pod() else saved))
    # a RunPod pod's own VNC password is taken at any length (it opens its remote desktop too); anywhere else the
    # image runs (Vast.ai: plain http on a public address) a password is 8 characters or more, as at home
    pod_pwd = on_runpod() and not a.password and not os.environ.get("FIZGIG_PASSWORD") and pwd == os.environ.get(
        "VNC_PASSWORD")
    if pwd and len(pwd) < 8 and not pod_pwd:
        sys.exit("The web UI password needs at least 8 characters (Preferences > Web UI, web_password in "
                 "prefs.json, FIZGIG_PASSWORD or --password).")
    host = a.host or ("0.0.0.0" if pwd else "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1") and not pwd:
        sys.exit("Listening beyond localhost needs a password: set one in Preferences > Web UI (web_password in "
                 "prefs.json), or use FIZGIG_PASSWORD or --password.")
    if a.open and not on_pod():
        from fizgig.web.port import is_fizgig
        running = a.port or saved_port(load_prefs())
        if is_fizgig(running):                 # Fizgig is up already (the app window's, say): the browser on it
            import webbrowser
            print(f"Fizgig is already running on port {running}: opening it.")
            webbrowser.open(f"http://127.0.0.1:{running}/")
            from fizgig.web.startup_ready import ready
            ready()
            return
    run_server(host, a.port, password=pwd, password_arg=bool(a.password), open_browser=a.open and not on_pod())


if __name__ == "__main__":
    main()
