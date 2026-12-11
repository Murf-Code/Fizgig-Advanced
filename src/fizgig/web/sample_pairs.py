"""Paired likeness for style LoRAs: a sample prompt can be tied to one training image (picked on the Samples tab with
the Likeness picker), and every preview of that prompt is scored against its own image - whole-image DINOv2 (the same
pinned model as the look match), on the CPU. Prompts without an image stay unscored.

Pairings live in the settings as SAMPLE_PAIRS, a JSON list of {"index", "hash", "image"}: `index` counts the prompt
lines the trainer reads (blank and # lines skipped), `hash` is FNV-1a of that line (the app computes the same), so an
edited prompt is never scored against the wrong image and a moved one follows its text. At launch the resolved
pairings are written beside the previews as `.pairs_<run>.json` (like the trainer's `.prompts_<run>.json`), so they
survive a resume and the gallery can score without the form. Scores go to likeness.json's "paired" section:
{"<sample file>": {"score": 0.81, "image": "0123.png", "index": 0, "identity": {...}}}."""

import json
import os
import re
import threading

PICS = (".png", ".jpg", ".jpeg", ".webp")
_SAMPLE = re.compile(r"^(?P<run>.+)_e(?P<epoch>\d{6})_(?P<idx>\d{2})_")
_lock = threading.Lock()
_busy = set()
_refresh = set()
_model = {}


def prompt_hash(text) -> str:
    """FNV-1a 32-bit over the stripped line's UTF-8 bytes (app.js promptHash gives the same)."""
    h = 0x811C9DC5
    for b in str(text or "").strip().encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def prompt_lines(raw):
    """The training preview's conditioning text, not its seed annotation."""
    from fizgig.families.sample_prompts import prompt_entries
    return [text for text, _ in prompt_entries(raw, legacy_flags=True)]


def parse(value):
    try:
        v = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return []
    return [p for p in (v or []) if isinstance(p, dict) and p.get("image") and p.get("hash")] if isinstance(v, list) else []


def resolve(pairs, prompts):
    """Match saved pairings to the prompts as they are now: same index and hash -> ok; the hash at another index ->
    follows the text there; otherwise stale (not scored). Returns ([{index, hash, image}], [stale pairs])."""
    hashes = [prompt_hash(p) for p in prompt_lines(prompts)]
    ok, stale, used = [], [], set()
    for p in parse(pairs):
        i = p.get("index")
        if isinstance(i, int) and 0 <= i < len(hashes) and hashes[i] == p["hash"] and i not in used:
            j = i
        else:
            j = next((k for k, h in enumerate(hashes) if h == p["hash"] and k not in used), None)
        if j is None:
            stale.append(p)
        else:
            used.add(j)
            ok.append({"index": j, "hash": p["hash"], "image": p["image"]})
    return sorted(ok, key=lambda p: p["index"]), stale


def dataset_rel(name):
    """A picked training image -> its path from the training folder, "/"-separated: a bare name stays a name, an
    Include sub-folders pick keeps its "sub/" ("sub/0001.png"); a drive, a leading slash, "." and ".." are dropped,
    so it never leaves the folder."""
    parts = str(name or "").replace("\\", "/").split("/")
    return "/".join(x for x in parts if x not in ("", ".", "..") and ":" not in x)


def sidecar(samples_dir, run):
    return os.path.join(samples_dir, f".pairs_{run}.json")


def sidecar_text(pairs, prompts, dataset_dir):
    """What launch writes: the resolved pairings with the image's full path."""
    ok, _ = resolve(pairs, prompts)
    for p in ok:
        p["path"] = os.path.join(dataset_dir or "", *dataset_rel(p["image"]).split("/"))
    return json.dumps({"pairs": ok})


def read_sidecar(samples_dir, run):
    try:
        with open(sidecar(samples_dir, run), encoding="utf-8") as f:
            d = json.load(f)
        return [p for p in d.get("pairs") or [] if isinstance(p, dict)]
    except (OSError, ValueError, AttributeError):
        return []


def _epoch_prompts(samples_dir, run):
    try:
        with open(os.path.join(samples_dir, f".prompts_{run}.json"), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def embed(path):
    """Whole-image DINOv2-base CLS (face_utils' pinned model and preprocessing), L2-normalised."""
    import numpy as np
    import torch
    from fizgig.utils.upright import open_upright
    from fizgig import face_utils as fu
    if "m" not in _model:
        from transformers import AutoModel
        _model["m"] = fu._hf_pretrained(AutoModel, fu._DinoV2.model_id, fu._DinoV2.revision).to("cpu", torch.float32).eval()
    x = fu._preprocess(open_upright(path), 256, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    with torch.no_grad():
        v = _model["m"](pixel_values=torch.from_numpy(x)).pooler_output[0].float().numpy()
    return v / (np.linalg.norm(v) + 1e-8)


def _file_identity(path):
    """A stable cache key for the actual file, not just its display name."""
    st = os.stat(path)
    return [os.path.normcase(os.path.realpath(path)), st.st_dev, st.st_ino,
            st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _pairings(samples_dir, run):
    return {p["index"]: p for p in read_sidecar(samples_dir, run)
            if type(p.get("index")) is int and isinstance(p.get("path"), str) and p["path"] and p.get("hash")}


def _ref_identity(pair, cache):
    path = pair["path"]
    if path not in cache:
        try:
            cache[path] = _file_identity(path)
        except (OSError, TypeError, ValueError):
            cache[path] = None
    return cache[path]


def _keep_current_scores(scores, run, pairs):
    """Invalidate this run's changed or removed active slots, not other runs."""
    refs = {}
    keep = set(scores)
    if not pairs:           # completely off: preserve history until re-enabled
        return keep
    for name, row in scores.items():
        m = _SAMPLE.match(name)
        if not m or m["run"] != run:
            continue
        pair = pairs.get(int(m["idx"]))
        ident = (row or {}).get("identity") or {}
        ref = _ref_identity(pair, refs) if pair else None
        if ref is None or ident.get("reference") != ref or ident.get("prompt") != pair["hash"]:
            keep.discard(name)
    return keep


def score_pass(samples_dir, embed_fn=embed):
    """Score every not-yet-scored preview of a paired prompt in the folder; returns how many were added. A preview
    whose epoch recorded a different prompt at that index (a live prompt change) is skipped."""
    from fizgig.web import gallery_likeness as gl
    from fizgig.web.server import picture_prompt, round_prompts
    try:
        files = sorted(e.name for e in os.scandir(samples_dir) if e.is_file() and e.name.lower().endswith(PICS))
    except OSError:
        return 0
    done = gl.read(samples_dir).get("paired") or {}
    side, rec, rounds, refs, new = {}, {}, {}, {}, {}
    keep = set(files)
    for f in files:
        m = _SAMPLE.match(f)
        if not m:
            continue
        run, ep, idx = m["run"], str(int(m["epoch"])), int(m["idx"])
        if run not in side:
            side[run] = _pairings(samples_dir, run)
            rec[run] = _epoch_prompts(samples_dir, run)
            rounds[run] = round_prompts(samples_dir, run)
        p = side[run].get(idx)
        if not p:
            # Active plans can remove individual slots. A completely empty
            # plan instead means paired mode is off; keep its history.
            if side[run]:
                keep.discard(f)
            continue
        prompt = picture_prompt(rounds[run], f, int(ep), idx)
        if prompt is None:
            said = rec[run].get(ep)
            if isinstance(said, list):
                if idx >= len(said):
                    keep.discard(f)
                    continue
                prompt = said[idx]
        if prompt is not None and prompt_hash(prompt) != p["hash"]:
            keep.discard(f)
            continue
        sample = os.path.join(samples_dir, f)
        try:
            ref_id, sample_id = _file_identity(p["path"]), _file_identity(sample)
        except (OSError, KeyError, TypeError):
            keep.discard(f)
            continue
        identity = {"reference": ref_id, "sample": sample_id, "prompt": p["hash"]}
        if (done.get(f) or {}).get("identity") == identity:
            continue
        key = tuple(ref_id)
        if key not in refs:
            refs[key] = embed_fn(p["path"])
        e = embed_fn(sample)
        new[f] = {"score": round(float(sum(a * b for a, b in zip(refs[key], e))), 4),
                  "image": os.path.basename(p["path"]), "index": idx, "identity": identity}

    # Re-read the pairing at publication, not just the pixels: the picker
    # can change or clear the slot during embedding. Serialize publication
    # with update() so the newly selected pairing cannot receive an old score.
    with _lock:
        scores = gl.read(samples_dir).get("paired") or {}
        current = {run: _pairings(samples_dir, run) for run in side}
        keep_current = set(scores)
        for name in set(done) - keep:
            m = _SAMPLE.match(name)
            run = m["run"] if m else None
            if scores.get(name) == done[name] and (
                    not os.path.isfile(os.path.join(samples_dir, name)) or
                    (run in current and current[run] == side[run])):
                keep_current.discard(name)
        for run, pairs in current.items():
            if pairs != side[run]:
                keep_current.intersection_update(_keep_current_scores(scores, run, pairs))

        valid, refs = {}, {}
        for f, row in new.items():
            m = _SAMPLE.match(f)
            pair = current[m["run"]].get(row["index"])
            ident = row["identity"]
            ref = _ref_identity(pair, refs) if pair else None
            if ref != ident["reference"] or pair["hash"] != ident["prompt"]:
                if current[m["run"]] and scores.get(f) == done.get(f):
                    cached = (scores.get(f) or {}).get("identity") or {}
                    if ref is None or cached.get("prompt") != pair["hash"] or cached.get("reference") != ref:
                        keep_current.discard(f)
                continue
            try:
                same_sample = _file_identity(os.path.join(samples_dir, f)) == ident["sample"]
            except OSError:
                same_sample = False
            if same_sample:
                valid[f] = row
            elif scores.get(f) == done.get(f):
                keep_current.discard(f)
        if valid or set(scores) - keep_current:
            gl.merge_paired(samples_dir, valid, keep_current)
    return len(valid)


def update(samples_dir, run, prompts, pairs, dataset_dir):
    """Mid-run pairing (the Samples tab, no relaunch): rewrite .pairs_<run>.json from the form as it is now - the
    launch rule: written when something is paired, emptied when nothing is and a file exists - then score."""
    if not samples_dir or not run or os.path.basename(str(run)) != str(run) or not os.path.isdir(samples_dir):
        raise ValueError("No samples folder for this run yet.")
    from fizgig.web import gallery_likeness as gl

    text = sidecar_text(pairs, prompts, dataset_dir)
    resolved = {p["index"]: p for p in json.loads(text)["pairs"]}
    n = len(resolved)
    side = sidecar(samples_dir, run)
    with _lock:
        if n or os.path.exists(side):
            tmp = side + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, side)
        if n:
            scores = gl.read(samples_dir).get("paired") or {}
            keep = _keep_current_scores(scores, run, resolved)
            if set(scores) - keep:
                gl.merge_paired(samples_dir, {}, keep)
            key = _folder_key(samples_dir)
            if key in _busy:
                _refresh.add(key)
    if n:
        kick(samples_dir)
    return n


def _folder_key(samples_dir):
    return os.path.normcase(os.path.realpath(samples_dir))


def kick(samples_dir):
    """One background pass (the gallery's poll calls this); nothing when a pass is already running for the folder."""
    if not samples_dir or not os.path.isdir(samples_dir) or not any(
            f.startswith(".pairs_") for f in os.listdir(samples_dir)):
        return
    key = _folder_key(samples_dir)
    with _lock:
        if key in _busy:
            return
        _busy.add(key)

    def go():
        while True:
            try:
                score_pass(samples_dir)
            except Exception as e:      # a broken model download must not take the gallery down
                print(f"[likeness] paired scoring stopped: {e}", flush=True)
            with _lock:
                if key not in _refresh:
                    _busy.discard(key)
                    return
                _refresh.discard(key)
    threading.Thread(target=go, daemon=True).start()
