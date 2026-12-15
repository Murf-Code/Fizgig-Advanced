"""The web UI's Image Prep: a prep run (resize / PNG / face close-ups) and the Look Consistency Filter's scan, each
in a background thread on the Fizgig machine, with their state for the page to poll. The work itself is
fizgig/dataset/prep.py - the same code the desktop app's Image Prep tab runs. Face tools run on the CPU, with the face
finder and look match Image Prep's face settings pick (face_utils: InsightFace / YOLO / Auto, ArcFace / DINOv2).
"""
import base64
from contextlib import contextmanager
import io
import json
import os
import threading
import time

from fizgig.dataset import prep, prep_progress
from fizgig.utils.upright import upright


def flatten(image, background=(255, 255, 255)):
    """Defer the tensor-backed image module until an actual Prep operation."""
    from fizgig.utils.image import flatten as flatten_image
    return flatten_image(image, background)

_lock = threading.Lock()
_job = {"state": "idle", "log": "", "folder": "", "started": 0.0}
_look = {"state": "idle", "folder": "", "baselines": [], "scores": {}, "progress": [0, 0], "error": "",
         "embedder": "", "thresholds": None, "decision": ""}
_embed_cache = {}             # (path, mtime, embedder settings) -> embedding or None
_detector = None
_embedders = {}               # FaceEmbedder.settings_key -> FaceEmbedder (one per look match in use)
_model_lock = threading.Lock()


def faces_available() -> bool:
    """Whether the face finder Image Prep's face settings pick can run here (the default, InsightFace: InsightFace,
    OpenCV and onnxruntime installed, as before)."""
    try:
        from fizgig.face_utils import FaceDetector
        return bool(FaceDetector().available)
    except Exception:
        return False


def _face_detector():
    """The face finder for the current face settings; made again when they change."""
    global _detector
    from fizgig.face_utils import FaceDetector
    with _model_lock:
        fresh = FaceDetector()
        if _detector is None or _detector.settings_key != fresh.settings_key:
            _detector = fresh
    return _detector


def face_embedder(settings=None):
    """The FaceEmbedder for these face settings (default: prefs.json), one per look match: the model loads once."""
    from fizgig.face_utils import FaceEmbedder
    fresh = FaceEmbedder(settings=settings)
    with _model_lock:
        return _embedders.setdefault(fresh.settings_key, fresh)


def session_embedder(paths, log=None):
    """(embedder, decision message) for one scoring session over these pictures: with Auto look match, ArcFace for a
    human set and DINOv2 for a furry / anime / mixed one (face_utils.decide_look_match) - never a mix of the two."""
    from fizgig.face_utils import decide_look_match
    d = decide_look_match(list(paths), log=log)
    return face_embedder(d.settings), ("" if d.kind == "explicit" else d.message)   # only Auto's choice is news


FACE_DETECTOR_LABELS = {"insightface": "People (InsightFace, the default)",
                        "yolo": "Anime/furry/drawn (YOLO model)",
                        "auto": "Both, for sets with people and characters"}
FACE_IDENTITY_LABELS = {"arcface": "People (the default)", "dinov2": "Anime/furry/drawn",
                        "auto": "Auto (Decide for each set)"}


def face_settings():
    """Image Prep's face settings for the page: the saved values (prefs.json face_*), the choices, and what they come
    to (the YOLO model actually used, whether the finder can tell gender)."""
    from fizgig import face_utils as F
    st = F.load_face_settings()
    try:
        with open(F.PREFS_FILE, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = {}
    det = F.FaceDetector(settings=st)
    return {"detector": st["face_detector"], "identity": st["face_identity"],
            "yolo_model": str(saved.get("face_yolo_model") or ""), "auto_threshold": st["face_auto_threshold"],
            "detectors": [[k, FACE_DETECTOR_LABELS[k]] for k in ("insightface", "yolo", "auto")],
            "identities": [[k, FACE_IDENTITY_LABELS[k]] for k in ("arcface", "dinov2", "auto")],
            "defaults": {"detector": F.FACE_SETTING_DEFAULTS["face_detector"],
                         "identity": F.FACE_SETTING_DEFAULTS["face_identity"]},
            "finder": det.describe(), "has_gender": det.has_gender,
            "insightface": F.is_insightface_available(), "local_model": F.LOCAL_YOLO_DEFAULT,
            "detector_models": _detector_info(saved), "synonyms": _synonyms(), **_class_info()}


def _synonyms():
    from fizgig.dataset import detectors
    return detectors.SYNONYMS


def _detector_info(saved):
    """The Body-part and watermark detectors for the page, each with the class names it finds when installed."""
    from fizgig.dataset import detectors
    out = detectors.info(saved)
    for m in out:
        m["names"] = []
        if m["installed"] and m["kind"] == "body":
            b = detectors.load(m["key"], detectors.model_path(m["key"], saved))
            m["names"] = list((b.all_classes() if b is not None else {}).values())
    return out


def _class_info():
    """face_settings()'s YOLO part: the model's classes besides the face one, and every class name (Find this phrases
    the model finds itself, so SAM 3.1 isn't needed for them)."""
    b = _yolo()
    try:
        names = list(b.all_classes().values()) if b is not None else []
    except Exception:
        names = []
    return {"classes": yolo_classes(b) if b is not None else [], "yolo_names": names}


def save_face_settings(b):
    """Check and save the face settings sent by the page (only the keys given); the face finder and the look match
    pick them up on their next use."""
    from fizgig import face_utils as F
    ch = {}
    if "detector" in b:
        if b["detector"] not in F.DETECTORS:
            raise ValueError("Unknown face finder.")
        ch["face_detector"] = b["detector"]
    if "identity" in b:
        if b["identity"] not in F.IDENTITIES:
            raise ValueError("Unknown look match.")
        ch["face_identity"] = b["identity"]
    if "yolo_model" in b:
        m = str(b["yolo_model"] or "").strip().strip('"')
        full = m if not m or os.path.isabs(m) else os.path.join(F._HERE, m)
        if m and not (full.lower().endswith(".onnx") and os.path.isfile(full)):
            raise ValueError("Choose an existing ONNX face model, or select a local .pt file in Image Prep to convert.")
        ch["face_yolo_model"] = m
    if isinstance(b.get("detectors"), dict):        # Body-part and watermark detectors: {key: .onnx path or ""}
        from fizgig.dataset import detectors
        for k, p in b["detectors"].items():
            if k not in detectors.MODELS:
                raise ValueError("Unknown detector.")
            ch[f"detector_{k}"] = detectors.check_path(p)
    if any(k in b for k in ("detector_on", "detector_add", "detector_remove")):
        from fizgig.dataset import detectors
        pr = detectors._prefs()
        off, custom = list(pr.get("detector_off") or []), list(pr.get("detector_custom") or [])
        known = set(detectors.MODELS) | {m.get("key") for m in custom if isinstance(m, dict)}
        if isinstance(b.get("detector_on"), dict):    # {key: true/false} - the per-model toggles
            for k, on in b["detector_on"].items():
                if k not in known:
                    raise ValueError("Unknown detector.")
                off = [x for x in off if x != k] + ([] if on else [k])
        if isinstance(b.get("detector_add"), dict):   # {path, label, kind} - Add model (a file or a folder)
            a = b["detector_add"]
            path = detectors.resolve_model_file(a.get("path"))
            if any(isinstance(m, dict) and m.get("path") == path for m in custom):
                raise ValueError("That model is already in the list.")
            n = 1
            while f"custom{n}" in known:
                n += 1
            label = str(a.get("label") or "").strip() or os.path.splitext(os.path.basename(path))[0]
            custom.append({"key": f"custom{n}", "label": label[:60], "path": path,
                           "kind": "watermark" if a.get("kind") == "watermark" else "body"})
        if b.get("detector_remove"):                  # only takes it off the list - the file is never touched
            k = str(b["detector_remove"])
            if k in detectors.MODELS:
                raise ValueError("Built-in detectors can't be removed - switch them off instead.")
            custom = [m for m in custom if not (isinstance(m, dict) and m.get("key") == k)]
            off = [x for x in off if x != k]
        ch["detector_off"], ch["detector_custom"] = off, custom
    if "auto_threshold" in b:
        try:
            v = float(b["auto_threshold"])
        except (TypeError, ValueError):
            raise ValueError("The Auto threshold is a number from 0 to 1.")
        if not 0.0 <= v <= 1.0:
            raise ValueError("The Auto threshold is a number from 0 to 1.")
        ch["face_auto_threshold"] = v
    return ch


def busy() -> bool:
    with _lock:
        return _job["state"] == "running" or _look["state"] == "running"


@contextmanager
def _reserve_prep():
    """Serialize prep and detector reservations in both directions."""
    from fizgig.dataset import detector_import, watermark_install
    with watermark_install.start_lock:
        if (detector_import.status()["state"] == "running"
                or watermark_install.status()["state"] == "running"):
            raise ValueError("Wait for the current YOLO detector conversion or installation to finish.")
        with _lock:
            yield


# ---- a prep run -------------------------------------------------------------------------------------------------
def status(since=0):
    with _lock:
        log = _job["log"]
        return {"state": _job["state"], "folder": _job["folder"], "log": log[since:], "size": len(log),
                "kind": _job.get("kind", ""), "started": _job.get("started", 0.0),
                "progress": dict(_job.get("progress", {}))}


def _progress(done, total):
    with _lock:
        p = _job["progress"]
        p.update(done=done, total=total)


def _phase(label, offset=0, extra=0, total=None):
    with _lock:
        _job["progress"] = {"done": 0, "total": total, "label": label, "offset": offset, "extra": extra}


def _with_progress(work):
    with prep_progress.reporting(_progress):
        work()


def _log(text):
    with _lock:
        _job["log"] = (_job["log"] + text)[-400_000:]


def _yolo():
    """The YOLO face model when it is the face finder (face_utils.yolo_backend), loaded, or None."""
    from fizgig import face_utils as F
    return F.yolo_backend()


def yolo_classes(backend=None):
    """The YOLO face model's other classes ([{label, name}]; [] for a face-only model, or when the face finder isn't
    the YOLO one). Other… sends a Find this phrase naming one of them to the YOLO model."""
    from fizgig import face_utils as F
    b = backend if backend is not None else _yolo()
    if b is None:
        return []
    try:
        extra = b.extra_classes()
    except Exception:
        return []
    return [{"label": F.class_label(n), "name": n} for _k, n in extra.items()]


def yolo_words(words, backend=None):
    """{phrase: class id} for each phrase that names one of the YOLO face model's classes (case, spaces, _ and -
    ignored: 'paw pads' is 'pawpads'). {} when the face finder isn't the YOLO one."""
    from fizgig import face_utils as F
    b = backend if backend is not None else _yolo()
    if b is None or not words:
        return {}
    try:
        names = b.all_classes()
    except Exception:
        return {}
    keys = {F.class_key(n): k for k, n in names.items()}
    keys.update({F.class_key(F.class_label(n)): k for k, n in names.items()})
    return {w: keys[F.class_key(w)] for w in words if F.class_key(w) in keys}


def _log_quiet(_t):
    pass


def find_words(face_label, find, backend=None):
    """With the Face dropdown on Other…: (the phrases to find, the SAM 3.1 file), checked - ValueError with a plain
    note when the box is empty, or SAM 3.1 is needed (a phrase that isn't one of the YOLO face model's classes) and
    isn't downloaded. The SAM file is "" when the YOLO model finds every phrase. An older build's "YOLO class: <name>"
    is Other… finding <name>. ([], "") for a face choice."""
    from fizgig.dataset import sammask
    from fizgig.user_data import MODELS_DIR
    face_label, find = prep.migrate_target(face_label, find)
    if not prep.is_other(face_label):
        return [], ""
    words = sammask.split_words(find)
    if not words:
        raise ValueError("Type what to find in Find this (e.g. hat, tail, hand).")
    from fizgig.dataset import detectors
    flat = list(dict.fromkeys(a for w in words for a in prep.split_or(w)))     # 'ass OR pussy': both choices
    routes = detectors.route(flat, detectors.stages(_log_quiet, backend if backend is not None else _yolo()))
    path = sammask.find_model(MODELS_DIR)
    if all(routes[w] for w in flat):
        return words, path or ""            # SAM 3.1 (when downloaded) only as the last resort
    if not path:
        raise ValueError("Finding by words needs SAM 3.1: press Download on the Masks card (further down this tab) "
                         "first.")
    return words, path


def thing_finder(words, sam_path, log=print, backend=None):
    """The ThingFinder for these phrases: the YOLO face model for the ones it has a class for, SAM 3.1 for the rest
    (loaded only when some phrase needs it). The caller holds sammask._use when sam_path is set."""
    from fizgig.dataset import detectors, sammask
    b = backend if backend is not None else _yolo()
    st = detectors.stages(log, b)
    factory = (lambda: sammask.segmenter(sam_path, log)) if sam_path else None
    return detectors.chain_finder(words, st, log=log, seg_factory=factory)


def keep_score(v, default=None):
    """Trim's keep score from the page: a number from 0 to 1 (ValueError otherwise); blank is the tagger's default
    (`default`, else the WD tagger's)."""
    from fizgig.dataset import wd_tagger
    if v is None or str(v).strip() == "":
        return wd_tagger.KEEP_SCORE if default is None else default
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = -1.0
    if not 0.0 < f < 1.0:
        raise ValueError("Keep tags scored at least: a number between 0 and 1, like 0.35.")
    return f


def add_score(v):
    """Add missing tags' score from the page: a number from 0 to 1 (ValueError otherwise); blank is 0.90."""
    from fizgig.dataset import wd_tagger
    if v is None or str(v).strip() == "":
        return wd_tagger.ADD_SCORE
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = -1.0
    if not 0.0 < f <= 1.0:
        raise ValueError("Add missing tags scored at least: a number between 0 and 1, like 0.90.")
    return f


DROP_FILE_NAME = "dropped_crop_tags.txt"
DROP_FILE_HEADER = """# Tags always dropped from crop captions (Image Prep's close-up crops; never Resize only).
# One per line or comma separated. * matches any words (* out of frame, imminent *). Case doesn't matter.
# What you crop to (the crop target) and your trigger word are never dropped, even if listed here.
# portrait and bust portrait stay on face crops and drop on every other close-up.
# Lines starting with # are ignored. Delete this file to get the default list back.
"""


def drop_file():
    """Always drop on crops' file: user_data/dropped_crop_tags.txt (FIZGIG_USER_DATA's when set)."""
    from fizgig import user_data
    return os.path.join(user_data.USER_DATA, DROP_FILE_NAME)


def drop_list():
    """Always drop on crops' patterns, read fresh from drop_file(); a missing file is written with the default list."""
    from fizgig.dataset.crop_captions import DROP_DEFAULT, drop_words
    path = drop_file()
    try:
        with open(path, encoding="utf-8-sig") as f:
            text = f.read()
    except FileNotFoundError:
        text = DROP_DEFAULT
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(DROP_FILE_HEADER + "\n" + DROP_DEFAULT + "\n")
        except OSError as e:
            _log(f"Couldn't write {path} ({e}); using the default drop list.")
    return drop_words("\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#")))


def caption_settings(c):
    """The page's caption settings for crops ({copy, trim, tagger, keep_score, ext, trigger, closeup, add,
    add_score, drop_list}), checked: (settings or
    None, the tagger's folder or ""). tagger is "wd-eva02" (the default) or "jtp3" (taggers.py). ValueError when Trim
    is on and that tagger isn't downloaded."""
    if not isinstance(c, dict):
        return None, ""
    from fizgig.dataset import taggers, wd_tagger
    from fizgig.user_data import MODELS_DIR
    from fizgig.web.captions import caption_ext
    name = taggers.pick(c.get("tagger"))
    mod = taggers.get(name)
    c = {"copy": c.get("copy", True) is not False, "trim": bool(c.get("trim")), "tagger": name,
         "keep_score": keep_score(c.get("keep_score"), mod.KEEP_SCORE), "ext": caption_ext(c.get("ext")),
         "trigger": str(c.get("trigger") or "").strip(), "closeup": c.get("closeup", True) is not False,
         "add": bool(c.get("add")), "add_score": add_score(c.get("add_score")) if c.get("add") else wd_tagger.ADD_SCORE,
         "drop_list": drop_list()}           # an older page's drop / drop_list are ignored: the file is the list
    folder = ""
    if c["copy"] and c["trim"]:
        folder = mod.find_model(MODELS_DIR)
        if not folder:
            raise ValueError(f"Trim tags that don't fit needs the {mod.LABEL}: press Download under it first, "
                             "or untick Trim.")
    return c, folder


def crop_captions(c, tagger=None):
    """Checked caption settings (caption_settings) as a CropCaptions, trimming with `tagger`; None for none."""
    if c is None:
        return None
    from fizgig.dataset.crop_captions import CropCaptions
    return CropCaptions(copy=c["copy"], ext=c["ext"], keep=[c["trigger"]], tagger=tagger if c["trim"] else None,
                        keep_score=c["keep_score"], closeup=c.get("closeup", True),
                        add_score=c["add_score"] if c.get("add") and c["trim"] else None,
                        drop=c["drop_list"] if "drop_list" in c else drop_list())


def _tagger(folder, name=None):
    from fizgig.dataset import taggers
    return taggers.get(name).Tagger(folder, log=_log)


def start(folder, mode, mp, face_label, padding, replace, find="", captions=None, fit_all=True, separate=False, crops_only=False, min_face=prep.MIN_FACE_PX):
    face_label, find = prep.migrate_target(face_label, find)    # an older build's "YOLO class: penis": Other…
    if not folder or not os.path.isdir(folder):
        raise ValueError("Choose the training folder on the Start tab first.")
    if mode not in prep.MODES:
        raise ValueError("Pick what to do.")
    words, sam_path = find_words(face_label, find) if mode in prep.FACE_MODES else ([], "")
    cap_settings, tagger_dir = caption_settings(captions) if mode in prep.FACE_MODES or mode == "Detail Crops (Style)" \
        else (None, "")
    if mode in prep.FACE_MODES and not words and not faces_available():
        raise ValueError("Face detection isn't installed on this machine: run install_fizgig.py to add it.")
    with _reserve_prep():
        if _job["state"] == "running":
            raise ValueError("A prep run is already going.")
        if _look["state"] == "running":
            raise ValueError("The Look Filter is scanning. Wait for it to finish.")
        _job.update(state="running", log="", folder=folder, started=time.time(), kind="prep",
                    progress={"done": 0, "total": None, "label": mode, "offset": 0, "extra": 0})

    def work():
        try:
            tagger = _tagger(tagger_dir, cap_settings["tagger"]) if tagger_dir else None
            try:
                caps = crop_captions(cap_settings, tagger)
                if words:
                    _things(words, sam_path, mode, folder, mp, face_label, padding, replace, caps, fit_all, separate)
                else:
                    det = _face_detector() if mode in prep.FACE_MODES else None
                    prep.Prep(_log, det, captions=caps).run(mode, folder, float(mp), face_label, float(padding),
                                                            bool(replace), bool(crops_only), int(float(min_face)))
            finally:
                if tagger is not None:
                    tagger.close()                        # the tagger is freed when the run ends
            _log("\nDone.\n")
            end = "done"
        except Exception as e:
            _log(f"\nERROR: prep failed — {type(e).__name__}: {e}\n")
            end = "failed"
        with _lock:
            _job["state"] = end
    threading.Thread(target=_with_progress, args=(work,), daemon=True).start()
    return {"ok": True}


def start_training_crops(folder, options, model):
    """Use the training crop worker, but publish a separate editable revision."""
    from pathlib import Path
    import subprocess
    import sys
    from fizgig.dataset import prepared_crops
    with _reserve_prep():
        if _job["state"] == "running" or _look["state"] == "running":
            raise ValueError("An Image Prep job is already running.")
        plan, revision, settings = prepared_crops.new_plan(folder, options, model)
        _job.update(state="running", log="", folder=folder, started=time.time(), kind="training_crops",
                    progress={"done": 0, "total": None, "label": "Training crops", "offset": 0, "extra": 0})

    def work():
        end = "failed"
        try:
            script = Path(__file__).resolve().parents[1] / "krea2" / "detail_crops.py"
            with subprocess.Popen([sys.executable, "-u", str(script), str(plan)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as proc:
                for line in proc.stdout:
                    _log(line)
                if proc.wait():
                    raise ValueError("Crop generation failed; previous reviewed crops are unchanged.")
            result = prepared_crops.publish(folder, plan, revision, settings)
            _log(f"\nPrepared {result['count']} editable crops. Review them in Caption Workbench.\n")
            end = "done"
        except Exception as exc:
            _log(f"\nERROR: {exc}\n")
        finally:
            with _lock:
                _job["state"] = end

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


def _things(words, sam_path, mode, folder, mp, face_label, padding, replace, caps=None, fit_all=False, separate=False):
    """A prep run with Other…: the YOLO face model finds the phrases it has a class for, SAM 3.1 the other words; SAM is
    freed from memory when the run ends."""
    from fizgig.dataset import sammask
    if not sam_path:                                   # the YOLO model finds it all: SAM 3.1 isn't touched
        finder = thing_finder(words, "", _log)
        finder.fit_all, finder.separate = bool(fit_all), bool(separate)
        prep.Prep(_log, None, finder, caps).run(mode, folder, float(mp), face_label, float(padding), bool(replace))
        return
    if not sammask._use.acquire(blocking=False):
        raise ValueError("SAM 3.1 is busy with a mask preview. Try again in a moment.")
    try:
        finder = thing_finder(words, sam_path, _log)
        finder.fit_all, finder.separate = bool(fit_all), bool(separate)
        prep.Prep(_log, None, finder, caps).run(mode, folder, float(mp), face_label, float(padding), bool(replace))
    finally:
        sammask._use.release()
        sammask.unload()


def test_things(path, words, sam_path):
    """Test Find this on one photo: the picture with what was found boxed and labelled with its
    name and score (the one each phrase crops to green), writes nothing."""
    from PIL import Image, ImageDraw
    from fizgig.dataset import sammask
    if not os.path.isfile(path):
        raise ValueError("That picture isn't there.")
    with Image.open(path) as img:
        img = upright(img).convert("RGB")
    if sam_path:
        if not sammask._use.acquire(blocking=False):
            raise ValueError("SAM 3.1 is busy. Try again in a moment.")
        try:
            finder = thing_finder(words, sam_path)
            hits = finder.find(img)
        finally:
            sammask._use.release()
    else:
        finder = thing_finder(words, "")
        hits = finder.find(img)
    if not hits:
        return {"faces": [], "image": None, "finder": finder.describe(), "things": True}
    picked = finder.per_word(finder.pick_or(hits) if hasattr(finder, "pick_or") else hits)
    shown = img.copy()
    d = ImageDraw.Draw(shown)
    lw = max(2, min(shown.size) // 250)
    for h in hits:
        col = (40, 200, 70) if h in picked else (240, 200, 40)
        d.rectangle(h.bbox, outline=col, width=lw)
        d.text((h.bbox[0] + lw + 2, h.bbox[1] + lw + 2), f"{h.gender} {h.score:.2f}", fill=col)
    shown.thumbnail((1400, 1400))
    buf = io.BytesIO()
    shown.save(buf, "JPEG", quality=88)
    return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
            "finder": finder.describe(), "things": True,
            "faces": [{"gender": h.gender, "area": int(h.area), "selected": h in picked, "source": h.source,
                       "score": round(h.score, 2)} for h in hits]}


def test_faces(path, face_label):
    """Test face detection on one photo: the picture with the faces boxed (the chosen one green) as a JPEG data URL,
    and each face found. Writes nothing."""
    from PIL import Image
    from fizgig.face_utils import draw_face_boxes
    if not os.path.isfile(path):
        raise ValueError("That picture isn't there.")
    det = _face_detector()
    faces = det.detect_all(path)
    if not faces:
        return {"faces": [], "image": None, "finder": det.describe()}
    job = prep.Prep(lambda _t: None, det)
    sel, _ = job.select_face(faces, prep.face_mode_of(face_label))
    hi = faces.index(sel) if sel in faces else None
    with Image.open(path) as img:
        img = upright(img)
        shown = draw_face_boxes(flatten(img), faces, highlight_index=hi).convert("RGB")
    shown.thumbnail((1400, 1400))
    buf = io.BytesIO()
    shown.save(buf, "JPEG", quality=88)
    return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
            "finder": det.describe(),
            "faces": [{"gender": f.gender, "area": int(f.area), "selected": i == hi,
                       "source": getattr(f, "source", "insightface")} for i, f in enumerate(faces)]}


# ---- the Look Consistency Filter --------------------------------------------------------------------------------
def _embed(path, embedder=None):
    """A face embedding through the (path, mtime, embedder) cache: re-scans and baseline swaps cost almost nothing.
    embedder: a session's (session_embedder); default the face settings' own."""
    emb = embedder or face_embedder()
    try:
        key = (path, os.path.getmtime(path), emb.settings_key)
    except OSError:
        return None
    if key not in _embed_cache:
        try:
            v = emb.embed(path)
        except Exception as e:
            print(f"[faces] {os.path.basename(path)}: {emb.label} failed ({type(e).__name__}: {e})", flush=True)
            v = None
        with _model_lock:
            _embed_cache[key] = v
    return _embed_cache[key]


def embed_face_box(path, embedder=None):
    """(embedding, bbox) for the largest face in a picture file - the desktop's _repair_embed_pil - on the session's
    embedder (default the face settings' own). The box is None when only the padded retry found the face (its box is
    in padded space). (None, None) without a face."""
    from PIL import Image
    emb = embedder or face_embedder()
    try:
        if emb.name == "arcface":       # read as before (OpenCV, unicode-safe): the same pixels, the same numbers
            import cv2
            import numpy as np
            raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.ndim == 3 and raw.shape[-1] == 4:     # see-through: on white
                a = raw[..., 3:].astype(np.float32) / 255.0
                raw = (raw[..., :3] * a + 255.0 * (1 - a)).round().astype(np.uint8)
            bgr = None if raw is None else (cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) if raw.ndim == 2 else raw[..., :3])
            return (None, None) if bgr is None else emb.embed_bgr(bgr)
        with Image.open(path) as img:
            return emb.embed_pil(flatten(upright(img)))
    except Exception:
        return None, None


def look_status():
    with _lock:
        scores = dict(_look["scores"])
        base = list(_look["baselines"])
        state, err, prog, folder = _look["state"], _look["error"], list(_look["progress"]), _look["folder"]
        thr, emb_label, decision = _look["thresholds"], _look["embedder"], _look["decision"]
    floor = (thr or prep.ARCFACE)["floor"]
    med, cut = prep.cutoff(scores, floor) if scores else (None, None)
    rows = []
    for p, s in scores.items():
        label, colour, blurb = prep.verdict(s, thr)
        rows.append({"path": p, "name": os.path.basename(p), "score": s, "verdict": label, "colour": colour,
                     "blurb": blurb, "baseline": p in base, "suggest": bool(cut is not None and s is not None
                                                                          and s < cut and p not in base)})
    rows.sort(key=lambda r: (r["score"] is None, r["score"] if r["score"] is not None else 0.0))   # worst first
    return {"state": state, "error": err, "progress": prog, "folder": folder, "baselines": base, "rows": rows,
            "median": med, "cutoff": cut, "embedder": emb_label, "decision": decision,
            "thresholds": thr or prep.ARCFACE}


def look_scan(folder, baselines):
    if not folder or not os.path.isdir(folder):
        raise ValueError("Choose the training folder on the Start tab first.")
    if not faces_available():
        raise ValueError("Face detection isn't installed on this machine: run install_fizgig.py to add it.")
    base = [os.path.normpath(b) for b in baselines or []]
    if len(base) != 3 or not all(os.path.isfile(b) for b in base):
        raise ValueError("Pick exactly 3 baseline pictures.")
    files = prep.look_files(folder)
    if not files:
        raise ValueError("No pictures in the training folder.")
    with _reserve_prep():
        if _look["state"] == "running":
            raise ValueError("A scan is already going.")
        if _job["state"] == "running":
            raise ValueError("Image prep is running. Wait for it to finish.")
        _look.update(state="running", folder=folder, baselines=base, scores={}, progress=[0, len(files)], error="",
                     embedder="", thresholds=None, decision="")

    def progress(i, total):
        with _lock:
            _look["progress"] = [i, total]

    def work():
        try:
            # one look match for the whole folder (Auto: decided from a sample of it), shown with the scores
            emb, msg = session_embedder(files, log=lambda m: print(m, flush=True))
            with _lock:
                _look.update(embedder=emb.label, thresholds=dict(emb.thresholds), decision=msg)
            scores = prep.score(files, base, lambda p: _embed(p, emb), progress)
            try:
                prep.save_scores(folder, base, scores, emb)     # for training's "Warm up look outliers"
            except OSError:
                pass
            with _lock:
                _look.update(state="done", scores=scores)
        except Exception as e:
            with _lock:
                _look.update(state="failed", error=str(e))
    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


def look_move(folder, paths, caption_ext=".txt"):
    """Move the marked pictures (and their captions) to excluded_by_look/; they leave the scan's list."""
    with _lock:
        if _look["state"] == "running":
            raise ValueError("A scan is going. Wait for it to finish.")
        known = set(_look["scores"])
    paths = [os.path.normpath(p) for p in paths or [] if os.path.normpath(p) in known]   # a marked baseline goes too
    moved, errors = prep.move_out(folder, paths, (".txt", caption_ext or ".txt"))
    with _lock:
        for p in moved:
            _look["scores"].pop(p, None)
    return {"moved": len(moved), "errors": errors, "dest": os.path.join(folder, "excluded_by_look"),
            "left": len(_look["scores"])}


# ---- Make masks (masked training) -------------------------------------------------------------------------------
def masks_available() -> bool:
    from fizgig.dataset import automask
    return automask.available()


def look_baselines(folder):
    """The Look Filter's three baselines saved with this folder (fizgig_look_scores.json), as paths; [] without."""
    try:
        with open(os.path.join(folder, "fizgig_look_scores.json"), encoding="utf-8") as f:
            names = json.load(f).get("baselines") or []
    except (OSError, ValueError):
        return []
    paths = [os.path.join(folder, n) for n in names]
    return paths if len(paths) == 3 and all(os.path.isfile(p) for p in paths) else []


def quick_check(kind, who):
    """Why the quick finder can't make these masks here (a message), or "" when it can (who: charmask.WHO)."""
    from fizgig.dataset import automask, charmask
    from fizgig.user_data import MODELS_DIR
    if who not in charmask.WHO:
        return "Pick who's in your pictures."
    if kind not in automask.KINDS:
        return "Pick what the masks should show."
    if who == "drawn" and kind not in charmask.DRAWN_KINDS:
        return "That one needs photos of real people: the character finder can't tell clothes from fur."
    if who != "drawn" and not automask.available():
        return "Making masks needs the ai-edge-litert package: run the updater (update_fizgig) to add it."
    if who != "photo" and not charmask.available():
        return "The character finder needs onnxruntime: run the updater (update_fizgig) to add it."
    if who != "photo" and not charmask.find_model(MODELS_DIR):
        return "The character finder isn't here yet: press Download on the masks card."
    return ""


def _head_finder():
    """The head finder for a drawn character's head kinds: the face settings' YOLO model (Fdetailer when it's there,
    else deepghs' anime head model, downloaded on first use)."""
    from fizgig.face_utils import FaceDetector
    det = FaceDetector(backend="yolo")
    if not det.available:
        raise ValueError("The head finder (a YOLO model) can't run here: see the face settings on this tab.")
    return det


class _LazyHeads:
    """The head finder for close-ups the character finder misses (charmask.drawn_mask), loaded on first use; where
    it can't run, no heads (the picture just gets no mask, as before)."""

    def __init__(self):
        self._det = None

    def detect_from_pil(self, img):
        if self._det is None:
            try:
                self._det = _head_finder()
            except Exception:
                self._det = False
        try:
            return self._det.detect_from_pil(img) if self._det else []
        except Exception:
            return []


def _heads_for(kind):
    """A drawn character's head finder: needed now for the head kinds, else only for close-ups (loaded if asked)."""
    from fizgig.dataset import charmask
    return _head_finder() if kind in charmask.HEAD_KINDS else _LazyHeads()


def start_masks(folder, kind, subject_only=False, overwrite=False, sam=None, who="photo", watermarks=False,
                wm_only=False, wm_trace="", rmbg=None):
    """Masks for every picture in the training folder (dataset/automask.py), as a prep run: the same log and state.
    sam: {"path", "include", "exclude", "drawn"} to make them with SAM 3.1 from words instead (dataset/sammask.py).
    who: the quick finder's "Who's in your pictures" (dataset/charmask.py WHO). watermarks: Mask watermarks - after the
    masks are made, the watermark detectors' finds are painted out of each picture's mask (dataset/detectors.py).
    wm_only: Just hide the watermarks - all white with the watermarks black, no finder or SAM loaded.
    wm_trace: SAM 3.1's file, to trace each watermark's shape inside its box ("" = the full boxes).
    rmbg: {"variant", "kind", "threshold", "grow", "feather", "megapixels", "refinish"} to make soft masks with
    RMBG-3.0 instead (dataset/rmbgmask.py); refinish remakes them from the saved mattes, no model."""
    from fizgig.dataset import automask, charmask
    from fizgig.user_data import MODELS_DIR
    if not folder or not os.path.isdir(folder):
        raise ValueError("Choose the training folder on the Start tab first.")
    if wm_only or watermarks:
        from fizgig.dataset import watermark_install
        setup = watermark_install.info()
        if setup["fetch"]["state"] == "running":
            raise ValueError("Wait for the watermark detector installation to finish.")
        if not setup["ready"]:
            raise ValueError("Install or enable a watermark detector on the masks card first.")
    if wm_only:
        sam, subject_only, watermarks, rmbg = None, False, False, None
    elif rmbg is not None:
        from fizgig.dataset import rmbgmask
        rmbgmask.settings(rmbg.get("kind") or "subject", rmbg.get("threshold"), rmbg.get("grow"), rmbg.get("feather"))
        why = "" if rmbg.get("refinish") else rmbgmask.why_not(MODELS_DIR, rmbg.get("variant") or "fp8")
        if why:
            raise ValueError(why)
        sam, subject_only = None, False
    elif sam is not None:
        if not sam.get("path"):
            raise ValueError("SAM 3.1 isn't here yet: press Download on the masks card.")
        if not sam.get("include"):
            raise ValueError("Type what the masks should show in Mask these (e.g. person).")
    else:
        why = quick_check(kind, who)
        if why:
            raise ValueError(why)
    bases = look_baselines(folder) if subject_only else []
    if subject_only and not bases:
        raise ValueError("Keeping only your subject needs the Look Filter's 3 baselines: choose them and scan the "
                         "folder (the last card on this tab) first.")
    if subject_only and not faces_available():
        raise ValueError("Face detection isn't installed on this machine: run install_fizgig.py to add it.")
    with _reserve_prep():
        if _job["state"] == "running":
            raise ValueError("A prep run is already going.")
        if _look["state"] == "running":
            raise ValueError("The Look Filter is scanning. Wait for it to finish.")
        _job.update(state="running", log="", folder=folder, started=time.time(), kind="mask",
                    progress={"done": 0, "total": len(prep.image_files(folder)) if wm_only else len(automask.pictures(folder)), "label": "Watermark masking" if wm_only else "Subject masking",
                              "offset": 0, "extra": len(prep.image_files(folder)) if watermarks else 0})
    from fizgig.dataset.masks import STOP
    STOP.clear()

    def work():
        try:
            what = "just the watermarks hidden (everything else is learned)" if wm_only else \
                ("with RMBG-3.0 (soft mattes" + (", remade from the saved mattes" if rmbg.get("refinish") else "")
                 + ")") if rmbg is not None else (f"with SAM 3.1, {', '.join(sam['include'])}"
                    + (f" without {', '.join(sam['exclude'])}" if sam["exclude"] else "")
                    + (" (drawn or furry characters)" if sam.get("drawn") else "")) if sam is not None \
                else (charmask.KIND_LABELS_DRAWN[kind] if who == "drawn" else automask.KINDS[kind]).lower() \
                + {"photo": "", "drawn": ", with the character finder",
                   "auto": ", photo or drawn decided for each picture"}[who]
            _log(f"Making masks: {what}"
                 + (" - only your subject where there are several people" if subject_only else "")
                 + (" (replacing masks already there)" if overwrite else " (masks already there are kept)") + "\n\n")
            subject = det = None
            wm = []
            if wm_only or watermarks:
                from fizgig.dataset import detectors
                wm = detectors.watermark_models(log=_log)
                if not wm:
                    raise ValueError("No enabled watermark detector could be loaded. Check the detector files.")
            if subject_only:
                emb = face_embedder()
                vecs = [v for v in (emb.embed_pil(_open_rgb(b))[0] for b in bases) if v is not None]
                if not vecs:
                    raise ValueError("no face found in the Look Filter's baselines")
                subject, det = ((lambda crop: emb.embed_pil(crop)[0]), vecs), _face_detector()
            if wm_only:
                c = detectors.watermarks_only_folder(folder, wm, overwrite=overwrite, log=_log,
                                                     tracer=_wm_tracer(wm_trace))
            elif rmbg is not None:
                from fizgig.dataset import rmbgmask
                edges = {"kind": rmbg.get("kind") or "subject", "threshold": rmbg.get("threshold"),
                         "grow": rmbg.get("grow") or 0, "feather": rmbg.get("feather") or 0}
                if rmbg.get("refinish"):
                    c = rmbgmask.refinish_folder(folder, overwrite=True, log=_log, **edges)
                else:
                    c = rmbgmask.make_folder(folder, MODELS_DIR, variant=rmbg.get("variant") or "fp8",
                                             overwrite=overwrite, megapixels=float(rmbg.get("megapixels") or 1.0),
                                             log=_log, **edges)
            elif sam is not None:
                from fizgig.dataset import sammask
                c = sammask.make_folder(folder, sam["include"], sam["exclude"], sam["path"], overwrite=overwrite,
                                        subject=subject, detector=det, log=_log, drawn=bool(sam.get("drawn")))
            elif who == "photo":
                c = automask.make_folder(folder, kind, MODELS_DIR, overwrite=overwrite, subject=subject, detector=det,
                                         log=_log)
            else:
                chars = charmask.CharacterFinder(charmask.find_model(MODELS_DIR))
                heads = _heads_for(kind)
                try:
                    c = automask.make_folder(folder, kind, MODELS_DIR, overwrite=overwrite, subject=subject,
                                             detector=det, log=_log, who=who, characters=chars, heads=heads)
                finally:
                    chars.close()
            if watermarks and not c.get("stopped") and not STOP.is_set():
                _log("\nMasking watermarks...\n")
                with _lock:
                    offset = _job["progress"]["done"]
                _phase("Watermark exclusions", offset=offset, total=len(prep.image_files(folder)))
                detectors.watermark_folder(folder, wm, log=_log, tracer=_wm_tracer(wm_trace))
            st = c.get("stopped")
            with _lock:
                progress = dict(_job["progress"])
            incomplete = progress["total"] is None or progress["done"] < progress["total"] or bool(progress["extra"])
            stopped = bool(st) or (STOP.is_set() and incomplete)
            _log((f"\nStopped after {st[0]} of {st[1]} pictures: " if st else "\nStopped: " if stopped else "\nDone: ") + f"{c['made']} mask(s) written"
                 + (f", {c['kept']} already there kept" + (" (no watermark found)" if wm_only else "") if c["kept"] else "")
                 + (f", {c['no_person']} picture(s) with " + ("no watermark found (no mask, they train as normal)"
                    if wm_only else "nothing to mask") if c["no_person"] else "")
                 + (f", {c['merged']} mask(s) merged with watermarks" if c.get("merged") else "")
                 + (f", {c['removed']} old mask(s) removed (no watermark found, they train as normal)"
                    if c.get("removed") else "")
                 + (f", {c['skipped']} skipped" if c["skipped"] else "")
                 + ". Check them on the Captions tab (Show mask); paint over any that are wrong.\n"
                 + ("To remake the ones kept, tick Replace masks already there and press Make masks again.\n"
                    if c["kept"] and not wm_only else ""))
            end = "stopped" if stopped else "done"
        except Exception as e:
            _log(f"\nERROR: making masks failed — {type(e).__name__}: {e}\n")
            end = "failed"
        with _lock:
            _job["state"] = end
    threading.Thread(target=_with_progress, args=(work,), daemon=True).start()
    return {"ok": True}


def quick_preview(folder, kind, who, shown=()):
    """The quick finder's preview: 2 random pictures not shown yet with their masks over them, nothing written
    (sammask.preview_pictures picks them). Returns ([(name, PIL picture, share masked, "photo" / "character", a note:
    what was done or why nothing was found)], the next round's names or None)."""
    from fizgig.dataset import automask, charmask, sammask
    from fizgig.user_data import MODELS_DIR
    import numpy as np
    from PIL import Image
    why = quick_check(kind, who)
    if why:
        raise ValueError(why)
    pics, fresh = sammask.preview_pictures(folder, shown)
    seg = automask.Segmenter(automask.ensure_model(MODELS_DIR, lambda m: None)) if who != "drawn" else None
    chars = charmask.CharacterFinder(charmask.find_model(MODELS_DIR)) if who != "photo" else None
    heads = _heads_for(kind) if who != "photo" else None
    out = []
    for p in pics:
        with Image.open(p) as im:
            img = upright(im).convert("RGB")
        cls = seg.classes(img) if seg is not None else None
        char = chars.mask(img) if chars is not None else None
        drawn = who == "drawn" or (who == "auto" and not charmask.looks_like_photo(cls, char))
        note = ""
        if not drawn:
            m = automask.mask_from(cls, kind)
            if float(m.mean()) < automask.MIN_COVER:
                note = "no person found" if float(automask.mask_from(cls, "person").mean()) < 0.01 \
                    else "nothing of that kind found"
        else:
            m, note, _ = charmask.drawn_mask(char, kind, lambda: [f.bbox for f in (heads.detect_from_pil(img) or [])])
            if m is None:
                m = np.zeros(char.shape, np.float32)
        out.append((*sammask.overlay(os.path.basename(p), img, m), "character" if drawn else "photo", note))
    return out, fresh


def _wm_tracer(path, log=None):
    """SAM 3.1 tracing watermark shapes, loaded once (None: full boxes - not asked for, or it couldn't load)."""
    if not path:
        return None
    log = log or _log
    try:
        from fizgig.dataset import sammask
        log("Tracing watermark shapes with SAM 3.1 inside each box.\n")
        return sammask.watermark_tracer(path, log=log)
    except Exception as e:
        log(f"SAM 3.1 couldn't load ({type(e).__name__}: {e}) - the full watermark boxes are used.\n")
        return None


def stop_masks():
    """Make masks' Stop: the run finishes the picture it's on and ends, keeping the masks already written."""
    from fizgig.dataset.masks import STOP
    with _lock:
        if _job["state"] != "running":
            return {"ok": False}
    STOP.set()
    _log("\nStopping after this picture...\n")
    return {"ok": True}


def wm_preview(folder, shown=(), overwrite=False, trace=""):
    """Just hide the watermarks on 2 random pictures, nothing written: like quick_preview's shots."""
    from fizgig.dataset import detectors, sammask
    import numpy as np
    from PIL import Image
    wm = detectors.watermark_models(log=lambda m: None)
    if not wm:
        raise ValueError("No watermark detector is installed or switched on (see the YOLO detectors section).")
    pics, fresh = sammask.preview_pictures(folder, shown)
    tracer = _wm_tracer(trace, log=lambda m: None)
    out = []
    for p in pics:
        with Image.open(p) as im:
            img = upright(im).convert("RGB")
        arr = np.asarray(img)
        from fizgig.dataset.masks import mask_for
        old, base = mask_for(p), None
        if old and not overwrite:
            with Image.open(old) as o:
                base = np.asarray(o.convert("L").resize((arr.shape[1], arr.shape[0]))).copy()
        boxes = detectors.watermark_boxes(arr, wm)
        m = detectors.watermarks_only(arr.shape, boxes, base,
                                      detectors.watermark_cover(arr, boxes, tracer) if tracer else None)
        note = ("merged with its mask" if base is not None else "") if m is not None else \
            ("no watermark found: its mask is kept" if base is not None else "no watermark found: no mask, trains as normal")
        m = (np.ones(arr.shape[:2], np.float32) if base is None else base.astype(np.float32) / 255) if m is None \
            else m.astype(np.float32) / 255
        out.append((*sammask.overlay(os.path.basename(p), img, m), "photo", note))
    return out, fresh


def _open_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return flatten(im)
