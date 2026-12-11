"""Local, opt-in generated-sample nudity detection; never modifies an image.

Reuses Fizgig's existing user-installed ONNX body detectors and CPU backend.
If a complete body detector is not installed, the opt-in scan downloads a
small illustration-rating classifier once and reuses it locally. No images
are uploaded. This is a fallible display aid, not moderation.
"""
import json
import os
import threading
import time
from collections import OrderedDict

_LOCK = threading.Lock()
_CACHE = OrderedDict()
_CACHE_MAX = 2048
_EXPLICIT = ("nipples", "pussy", "anus", "penis", "testicles")
_SUPPLEMENT = ("boob",)
_RATING_REPO = "deepghs/anime_rating"
_RATING_REV = "46be80bfe01a415efa5aa7c025528cac82a8b88a"
_RATING_NAME = "mobilenetv3_sce_dist"
_RATING_SESSION = None
_RATING_LABELS = None
_RATING_RETRY_AT = 0.0


def _rating_files(detectors):
    from fizgig.utils import hf_public
    root = os.path.join(detectors.models_dir(), "sample-rating", _RATING_REV)
    files = []
    for name in ("meta.json", "model.onnx"):
        relative = _RATING_NAME + "/" + name
        local = os.path.join(root, _RATING_NAME, name)
        if not os.path.isfile(local):
            local = hf_public.download(repo_id=_RATING_REPO, revision=_RATING_REV,
                                       filename=relative, local_dir=root)
        files.append(local)
    return files


def _rating_result(labels, probs):
    import numpy as np
    probs = np.asarray(probs, dtype=float)
    if (len(labels) != 3 or set(labels) != {"safe", "r15", "r18"}
            or probs.shape != (3,) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()
            or abs(probs.sum() - 1) > 0.02):
        raise ValueError("Invalid rating output")
    scores = dict(zip(labels, probs))
    if scores["r15"] + scores["r18"] >= 0.5:
        return {"state": "flagged", "reason": "Possible NSFW content detected."}
    return {"state": "clear"}


def _rating(rgb, detectors):
    """CPU-only ONNX inference; caller serializes setup, downloads and inference."""
    global _RATING_SESSION, _RATING_LABELS, _RATING_RETRY_AT
    from PIL import Image
    import numpy as np
    try:
        if _RATING_SESSION is None:
            if time.monotonic() < _RATING_RETRY_AT:
                return {"state": "unknown", "reason": "Local classifier unavailable. Retry shortly."}
            import onnxruntime as ort
            meta, model = _rating_files(detectors)
            with open(meta, encoding="utf-8") as f:
                labels = json.load(f)["labels"]
            if len(labels) != 3 or set(labels) != {"safe", "r15", "r18"}:
                raise ValueError("Unexpected rating labels")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
            inp = session.get_inputs()[0]
            if len(inp.shape) != 4 or inp.shape[1] != 3:
                raise ValueError("Unexpected rating input")
            if "output" not in [out.name for out in session.get_outputs()]:
                raise ValueError("Unexpected rating output name")
            _RATING_LABELS, _RATING_SESSION = labels, session
        inp = _RATING_SESSION.get_inputs()[0]
        h, w = inp.shape[2:]
        h = h if isinstance(h, int) and h > 0 else 384
        w = w if isinstance(w, int) and w > 0 else 384
        image = Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        result = _RATING_SESSION.run(["output"], {inp.name: x})[0][0]
        return _rating_result(_RATING_LABELS, result)
    except Exception:
        _RATING_SESSION = _RATING_LABELS = None
        _RATING_RETRY_AT = time.monotonic() + 60
        return {"state": "unknown", "reason": "Local classifier setup or scan failed. Retry in a minute."}


def _model_signature(detectors):
    out = []
    for key in ("aio", "booru"):
        p = detectors.model_path(key)
        if p:
            try:
                st = os.stat(p)
                out.append((key, p, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    return tuple(out)


def _class_ids(detectors, model, words):
    names = model.all_classes()
    return sorted({i for w in words for i in detectors.classes_for(w, names)})


def _classify(path, detectors, models, rating=None):
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        im.thumbnail((1024, 1024))
        rgb = np.asarray(im)
    complete = False
    for key, model_path, *_ in models:
        model = detectors.load(key, path=model_path, conf=0.30)
        if model is None:
            continue
        ids = _class_ids(detectors, model, _EXPLICIT if key == "aio" else _EXPLICIT + _SUPPLEMENT)
        if not ids:
            continue
        if model.find_classes(rgb, ids):
            return {"state": "flagged", "reason": "Possible nudity detected."}
        if key == "aio":
            # A model with only unrelated classes cannot certify a negative.
            complete = all(_class_ids(detectors, model, (word,)) for word in ("penis", "pussy", "nipples"))
    if complete:
        return {"state": "clear"}
    if rating is not None:
        return rating(rgb, detectors)
    return {"state": "unknown", "reason": "NSFW detector missing or incomplete."}


def scan(path):
    from fizgig.dataset import detectors
    try:
        with _LOCK:  # one CPU inference at a time; no GPU/trainer allocation
            st = os.stat(path)
            models = _model_signature(detectors)
            key = (os.path.realpath(path), st.st_mtime_ns, st.st_size, models)
            if key in _CACHE:
                _CACHE.move_to_end(key)
                return dict(_CACHE[key])
            result = _classify(path, detectors, models, rating=_rating)
            if result["state"] != "unknown":
                _CACHE[key] = result
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
            return dict(result)
    except Exception:
        return {"state": "unknown", "reason": "Sample scan unavailable; click to reveal manually."}
