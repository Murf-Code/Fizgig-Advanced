"""Batch AI-caption images/clips in an isolated process, with any captioner in fizgig/captioners/,
or Fizgig Advanced's JTP-3 Hydra tagger (fizgig.dataset.tag_captions).

The Captions tab runs this so GPU memory stays out of the GUI process - and out of every training run: a captioner
loads nowhere else (the memory rule in fizgig/captioners/__init__.py). In --serve mode the model stays loaded between
jobs until the worker receives QUIT (e.g. when training starts).

Stdout protocol (flushed):
  READY
  INFO: ...
  PROGRESS: <current> <total>
  OK: <basename>
  FAIL: <basename> (<reason>)
  STOPPED
  DONE
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif", ".avif"}   # as the Captions tab (web/captions.py)
VIDEO_EXTENSIONS = {".mp4"}


def _quiet_worker_logs() -> None:
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    for name in (
        "transformers",
        "transformers.generation",
        "transformers.generation.utils",
        "fizgig.krea2.fp8_optimization_utils",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def _open_training_frame(path: str):
    from PIL import Image

    ext = os.path.splitext(path)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        from fizgig.utils.upright import open_upright
        return open_upright(path)
    try:
        import cv2

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("could not open video")
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
            ok, frame = cap.read()
            if not ok and n > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("could not read frame")
            return Image.fromarray(frame[:, :, ::-1])
        finally:
            cap.release()
    except Exception:
        from fizgig.minimax.clip import read_frames

        frames = read_frames(path)
        return Image.fromarray(frames[len(frames) // 2])


def picture(path: str):
    """What every captioner is handed: the file upright (a clip: its middle frame), see-through laid on white, RGB."""
    from fizgig.utils.image import flatten
    return flatten(_open_training_frame(path))


_CLIP_INSTRUCTION = (
    "These {count} pictures show one video clip in chronological order. Write one caption for the whole "
    "clip, covering the visible motion, actions and changes, not a description of each frame."
)


def clip_frames(path: str, count: int):
    """Sample the middle of each equal segment. Never keep full-resolution frames or decode an entire clip."""
    import cv2
    from PIL import Image

    if count not in (4, 8):
        raise ValueError("Choose 4 or 8 frames per clip.")
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        if not cap.isOpened():
            raise RuntimeError("could not open video")
        import math
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported) if math.isfinite(reported) and reported > 0 else 1
        indexes = sorted({min(total - 1, int((i + 0.5) * total / count)) for i in range(count)})
        pixel_budget = 1024 * 1024 // count
        for index in indexes:
            if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w * h > pixel_budget:
                scale = math.sqrt(pixel_budget / (w * h))
                width = max(1, min(pixel_budget, int(w * scale)))
                height = max(1, min(pixel_budget // width, int(h * scale)))
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("could not sample video frames; try the 1-frame mode")
    return frames


def _load_image_list(list_file: str) -> list[str]:
    out: list[str] = []
    with open(list_file, encoding="utf-8") as f:
        for line in f:
            p = line.strip()
            if p:
                out.append(p)
    return out


def _tag_key(tag: str) -> str:
    return " ".join(tag.casefold().replace("_", " ").split())


def _unique_tags(text: str, delimiter=",") -> str:
    seen, result = set(), []
    for tag in text.replace("\n", delimiter).split(delimiter):
        tag = tag.strip()
        key = _tag_key(tag)
        if tag and key not in seen:
            seen.add(key)
            result.append(tag)
    return (delimiter + " ").join(result)


def _split_caption(text: str, trigger="", delimiter=",", existing_format="") -> tuple[str, str]:
    """First line is the tag list; subsequent lines are freeform prose.
    Imported prose-only captions have no tag line. Prefer explicit format
    information when available, otherwise recognize sentence-like first lines.
    """
    import re
    text = text.strip()
    first, sep, rest = text.partition("\n")
    first = first.rstrip("\r")
    parts = [part.strip() for part in first.split(delimiter) if part.strip()]
    if existing_format == "prose":
        return "", text
    if existing_format == "tags":
        return first, rest
    short = sum(len(part.split()) <= 3 for part in parts)
    if len(parts) >= 3 and short >= (len(parts) * 4 + 4) // 5:
        return first, rest
    # One or two ordinary tags followed by prose are also a hybrid caption.
    sentence = bool(re.search(r"[.!?][\"'”’)]*$", first))
    long_clause = any(len(part.split()) >= 4 for part in parts)
    if long_clause or (sentence and len(parts) <= 2 and any(len(part.split()) >= 3 for part in parts)):
        return "", text
    return first, rest


def merge_caption(old: str, new: str, output_format: str, trigger: str = "",
                  delimiter=",", existing_format="") -> str:
    """Keep tags on line one, prose underneath; never mix prose into a tag list."""
    old, new, trigger = old.strip(), new.strip(), trigger.strip()
    delimiter = delimiter or ","
    if not old:
        return new
    if not new:
        return old
    if output_format not in ("tags", "natural"):
        return old if new in old.splitlines() else old + "\n" + new
    tags, prose = _split_caption(old, trigger, delimiter, existing_format)
    prefix = trigger + ", "
    has_prefix = bool(trigger and new.casefold().startswith(prefix.casefold()))
    if output_format == "natural":
        if has_prefix and (tags or prose):
            # A trigger already belongs to the existing caption, not every paragraph.
            new = new[len(prefix):].strip()
        if not new or new in prose.splitlines() or new == prose:
            return old
        return old + "\n" + new
    if has_prefix:
        new = new[len(prefix):].strip()
        if not tags and prose.casefold().startswith(prefix.casefold()):
            # Move the existing trigger to the new tag line exactly once.
            prose = prose[len(prefix):]
        if not any(_tag_key(t) == _tag_key(trigger) for t in tags.split(delimiter)):
            new = trigger + (", " + new if new else "")
    generated = _unique_tags(new, ",").split(",")
    seen = {_tag_key(t) for t in tags.split(delimiter) if t.strip()}
    added = []
    for tag in generated:
        tag = tag.strip()
        key = _tag_key(tag)
        if tag and key not in seen:
            seen.add(key)
            added.append(tag)
    if not added:
        return old
    tag_line = (tags.rstrip(delimiter + " ") + delimiter + " " if tags else "") + (delimiter + " ").join(added)
    return tag_line + ("\n" + prose if prose else "")


def _write_caption(path: str, caption: str, ext: str = ".txt", append=False,
                   output_format="", trigger="", delimiter=",", existing_format="") -> None:
    from fizgig.web import caption_review
    from fizgig.web.image_edit import write_atomic
    target = os.path.splitext(path)[0] + (ext or ".txt")
    with caption_review._lock:
        if caption_review.is_locked(os.path.dirname(path), os.path.basename(path)) or \
                caption_review.is_caption_locked(target):
            raise ValueError("Caption review lock: unlock the picture before AI captioning.")
        if append and os.path.isfile(target):
            from fizgig.dataset.caption_file import read_caption
            old = read_caption(target).strip()
            caption = merge_caption(old, caption, output_format, trigger, delimiter, existing_format)
        write_atomic(target, caption.encode("utf-8"))


class CaptionState:
    def __init__(self, desc, captioner, include_video: bool = False, backend="registry", tid=""):
        # old tests: CaptionState("tagger", "cpu", (tid, tagger), include_video)
        if desc == "tagger" and isinstance(include_video, (tuple, list)):
            tid, cap = include_video
            inc = bool(backend) if not isinstance(backend, str) else False
            self.desc, self.captioner, self.include_video = None, cap, inc
            self.backend, self.tid = "tagger", tid
            return
        self.desc, self.captioner, self.include_video = desc, captioner, include_video
        self.backend, self.tid = backend, tid


def _download_first(desc, files) -> None:
    """A captioner not on this machine yet is downloaded before it loads, saying so (#366): the page shows
    "Downloading ..." and then "Loading ... into memory", not one message for both."""
    from fizgig import captioners
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(files["repo"], revision=files["revision"], local_files_only=True)
    except Exception:
        print(f"INFO: Downloading {desc.label} (the first time only)...", flush=True)
        captioners.captioner_class(desc).fetch(desc, files)


def _load_state_from_config(config: dict, device: str) -> CaptionState:
    """config: {"captioner": a registry key, "files": {"path"} for one whose file Preferences holds, "include_video"}
    or {"backend": "tagger", "tagger": "jtp3", "models_dir": ...} for JTP-3 Hydra."""
    if config.get("backend") == "tagger":
        from fizgig.dataset import tag_captions
        tid = config.get("tagger") or ""
        print(f"INFO: Loading the {tid} tagger...", flush=True)
        tagger = tag_captions.load(tid, config.get("models_dir") or "",
                                   log=lambda s: print("INFO: " + str(s).strip(), flush=True))
        print("INFO: Tagger ready.", flush=True)
        return CaptionState(None, tagger, bool(config.get("include_video")), backend="tagger", tid=tid)
    from fizgig import captioners
    desc = captioners.get(config.get("captioner") or "")
    if desc is None:
        raise ValueError(f"unknown captioner {config.get('captioner')!r}")
    if isinstance(desc.files, captioners.HFRepo):
        files = {"repo": desc.files.repo, "revision": desc.files.revision, "code_revision": desc.files.code_revision}
    else:
        files = {"path": (config.get("files") or {}).get("path") or ""}
        if not files["path"]:
            raise ValueError(f"{desc.label} needs its model file")
    if isinstance(desc.files, captioners.HFRepo):
        _download_first(desc, files)
    free = None
    if device == "cuda" and desc.precisions:
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
    precision = captioners.pick_precision(desc, free)
    print(f"INFO: Loading {desc.label}" + (f" ({precision}, {free:.0f} GB free)" if precision and free is not None
                                            else f" ({precision})" if precision else "") + "...", flush=True)
    cap = captioners.make(desc, device, files, precision)
    cap.load()
    print("INFO: Model ready.", flush=True)
    return CaptionState(desc, cap, bool(config.get("include_video")))


def request_for(desc, job: dict):
    """The job's CaptionRequest, or (None, why) when the job doesn't give the captioner what it needs."""
    if desc is None or not hasattr(desc, "instruction"):
        return object(), ""          # a tagger: no instruction or task
    from fizgig.captioners import CaptionRequest
    instruction = ""
    if desc.instruction:
        instruction = str(job.get("instruction") or "").strip()
        if not instruction and job.get("instruction_file"):
            with open(job["instruction_file"], encoding="utf-8") as f:
                instruction = f.read().strip()
        if not instruction:
            return None, "no instruction"
    return CaptionRequest(task=job.get("task") or desc.default_task, instruction=instruction,
                          max_new_tokens=int(job.get("max_new_tokens") or 120),
                          system_prompt=str(job.get("system_prompt") or "")), ""


def caption_file(state: CaptionState, path: str, request, job: dict) -> str:
    """One file's caption as Fizgig writes it (the captioner's result finished, the trigger word first), or ""."""
    if state.backend == "tagger":
        from fizgig.dataset import tag_captions
        from fizgig import captioners
        cfg = tag_captions.settings(job.get("tags"), state.tid)
        text = tag_captions.caption(tag_captions.scored_tags(state.captioner, picture(path)),
                                    state.tid, cfg, job.get("trigger") or "")
        if not text:
            raise RuntimeError("no tag scored at least the min score")
        return captioners.with_trigger(text, job.get("trigger") or "")
    from fizgig import captioners
    instr = getattr(request, "instruction", "") or ""
    count = captioners.clip_frame_count(state.desc, job.get("clip_frames")) if state.include_video else 1
    if count > 1 and os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS:
        from dataclasses import replace
        frames = clip_frames(path, count)
        if len(frames) > 1:
            media = frames
            request = replace(request, instruction=_CLIP_INSTRUCTION.format(count=len(frames)) +
                              "\n\n" + instr)
        else:
            media = frames[0]
    else:
        media = picture(path)
    text = captioners.finish(state.captioner.caption(media, request),
                             threshold=float(job.get("threshold") or 0.35), leave_out=job.get("leave_out") or (),
                             underscores=bool(job.get("underscores")))
    if job.get("clean") == "e621" or captioners.is_e621_instruction(instr):
        text = captioners.clean_e621_tags(text)
    elif job.get("output_format") == "tags":
        # Preserve tag spelling; normalize delimiters and remove repetitions.
        text = _unique_tags(text)
    return captioners.with_trigger(text, job.get("trigger") or "")


def _run_job(state: CaptionState, job: dict) -> bool:
    """Caption images listed in job. Returns True if stopped early."""
    stop_file = (job.get("stop_file") or "").strip()
    images = _load_image_list(job["list_file"])
    allowed = IMAGE_EXTENSIONS | (VIDEO_EXTENSIONS if state.include_video else set())
    from fizgig.dataset.masks import is_mask_file
    images = [p for p in images if os.path.isfile(p) and os.path.splitext(p)[1].lower() in allowed
              and not is_mask_file(p)]
    total = len(images)
    if not total:
        print("FAIL: no images in list", flush=True)
        return False
    request, why = request_for(state.desc, job)
    if request is None:
        print(f"FAIL: {why}", flush=True)
        return False

    stopped = False
    for i, path in enumerate(images, 1):
        if stop_file and os.path.exists(stop_file):
            stopped = True
            break
        print(f"PROGRESS: {i} {total}", flush=True)
        base = os.path.basename(path)
        try:
            caption = caption_file(state, path, request, job)
            if not caption:
                print(f"FAIL: {base} (empty caption)", flush=True)
                continue
            _write_caption(path, caption, job.get("caption_ext") or ".txt",
                           append=bool(job.get("append")), output_format=job.get("output_format") or "",
                           trigger=job.get("trigger") or "", delimiter=job.get("delimiter") or ",",
                           existing_format=(job.get("existing_formats") or {}).get(path, ""))
            print(f"OK: {base}", flush=True)
        except Exception as exc:
            print(f"FAIL: {base} ({exc})", flush=True)

    print("STOPPED" if stopped else "DONE", flush=True)
    return stopped


def free(state: CaptionState) -> None:
    cap = state.captioner
    if cap is not None and hasattr(cap, "unload"):
        cap.unload()
    elif cap is not None and hasattr(cap, "close"):
        cap.close()
    state.captioner = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _serve(config_path: str) -> int:
    _quiet_worker_logs()
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        state = _load_state_from_config(config, device)
    except Exception as exc:
        print(f"FAIL: {exc}", flush=True)
        return 1

    print("READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line.startswith("RUN "):
            job_path = line[4:].strip()
            try:
                with open(job_path, encoding="utf-8") as f:
                    job = json.load(f)
                _run_job(state, job)
                if state.backend == "tagger":
                    # a tagger is heavy: free it and quit after this job (the Captions tab starts a fresh worker)
                    free(state)
                    return 0
            except Exception as exc:
                print(f"FAIL: job ({exc})", flush=True)
                print("DONE", flush=True)
                if state.backend == "tagger":
                    free(state)
                    return 0
            continue
        print(f"FAIL: unknown command {line!r}", flush=True)

    free(state)
    return 0


def setup_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch AI-caption (isolated process)")
    p.add_argument("--serve", action="store_true", help="Keep model loaded; read RUN/QUIT on stdin")
    p.add_argument("--config", default="", help="Worker config JSON (--serve)")
    p.add_argument("--captioner", default="", help="A captioner's key (fizgig/captioners/registry.py), e.g. qwen3vl")
    p.add_argument("--model_file", default="", help="Its model file, for one that doesn't download itself (qwen3vl)")
    p.add_argument("--list_file")
    p.add_argument("--trigger", default="")
    p.add_argument("--max_new_tokens", type=int, default=120)
    p.add_argument("--stop_file", default="")
    p.add_argument("--include_video", action="store_true")
    p.add_argument("--clip_frames", type=int, choices=(1, 4, 8), default=1,
                   help="Frames per clip for Qwen3-VL with --include_video (default: middle frame)")
    p.add_argument("--device", default=None)
    p.add_argument("--task", default="", help="One of the captioner's tasks (Florence: <DETAILED_CAPTION>...)")
    p.add_argument("--instruction_file", default="", help="The instruction, for a captioner that follows one")
    p.add_argument("--caption_ext", default=".txt")
    p.add_argument("--fetch", default="", help="Download a captioner's files now (its key), so it works offline")
    return p


def main() -> int:
    args = setup_parser().parse_args()

    if args.fetch:                               # Preferences' Download: the captioner's own fetch(), in this process
        from fizgig import captioners
        desc = captioners.get(args.fetch)
        if desc is None or not isinstance(desc.files, captioners.HFRepo):
            print(f"FAIL: {args.fetch} doesn't download itself", flush=True)
            return 1
        try:
            captioners.captioner_class(desc).fetch(desc, {"repo": desc.files.repo, "revision": desc.files.revision,
                                                          "code_revision": desc.files.code_revision})
        except Exception as exc:
            print(f"FAIL: {type(exc).__name__}: {exc}", flush=True)
            return 1
        print("DONE", flush=True)
        return 0

    if args.serve:
        if not args.config:
            print("FAIL: --config required with --serve", flush=True)
            return 1
        return _serve(args.config)

    if not args.captioner or not args.list_file:
        print("FAIL: --captioner and --list_file required", flush=True)
        return 1

    _quiet_worker_logs()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state = _load_state_from_config({"captioner": args.captioner, "include_video": args.include_video,
                                         "files": {"path": args.model_file}}, device)
    except Exception as exc:
        print(f"FAIL: {exc}", flush=True)
        return 1
    _run_job(state, {"list_file": args.list_file, "trigger": args.trigger, "max_new_tokens": args.max_new_tokens,
                     "stop_file": args.stop_file, "task": args.task, "instruction_file": args.instruction_file,
                     "caption_ext": args.caption_ext, "clip_frames": args.clip_frames})
    free(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
