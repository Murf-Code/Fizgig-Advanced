"""Caption only accepted crop pixels, using the existing captioner registry.
The tagger is unloaded before this worker is opened. Cache keys include the
model, crop pixels, source annotation, target hints and prompt revision.
"""
import hashlib
import json
from pathlib import Path
import re

from fizgig.dataset.annotation_format import parse_annotation

PROMPT = ("Write a concise, factual natural-language training caption for this close-up image. "
          "Describe only visible details, colors, materials, markings, pose fragments and framing. "
          "Do not infer the whole subject, scene, clothing or body parts outside the crop. "
          "Do not invent details, names or text. Begin directly with the visible subject, "
          "not 'this image shows'. Use one or two complete sentences, not a list of tags.")
VERSION = 1


def select_model(selected, qwen_path):
    """Reuse the Captions tab selection; use configured Qwen for prose if it is a tagger."""
    from fizgig import captioners
    selected = dict(selected or {})
    desc = captioners.get(selected.get("captioner") or "")
    if selected.get("backend") != "tagger" and desc and desc.kind == "sentences":
        if not isinstance(desc.files, captioners.PrefFile) or (selected.get("files") or {}).get("path"):
            return selected
    if qwen_path and Path(qwen_path).is_file():
        return {"captioner": "qwen3vl", "files": {"path": str(qwen_path)}}
    return None


def model_identity(config):
    from fizgig import captioners
    desc = captioners.get(config.get("captioner") or "")
    identity = {"config": config, "version": VERSION}
    if desc and isinstance(desc.files, captioners.HFRepo):
        identity["revision"] = [desc.files.repo, desc.files.revision, desc.files.code_revision]
    else:
        p = Path((config.get("files") or {}).get("path") or "")
        stat = p.stat()
        identity["file"] = [str(p.resolve()), stat.st_size, stat.st_mtime_ns]
    return identity


def _trigger(text, trigger):
    trigger = str(trigger or "").strip()
    if not trigger or trigger.lower() == "trigger_word":
        return ""
    # Only preserve a configured trigger that actually belongs to this source.
    if text.casefold().startswith((trigger + ",").casefold()):
        return trigger
    return ""


def compose(source, filtered, prose, trigger=""):
    """Never import synthetic discovery tags into natural-language annotations."""
    annotation = parse_annotation(source)
    if annotation.kind == "tags":
        return filtered
    prose = " ".join(str(prose or "").split())
    if not prose:
        raise ValueError("Empty crop caption")
    trigger = _trigger(source, trigger)
    if trigger and prose.casefold().startswith((trigger + ",").casefold()):
        prose = prose[len(trigger) + 1:].strip()
    if not prose:
        raise ValueError("Empty crop caption after trigger")
    if annotation.kind == "hybrid":
        # Take the first line even if filtering removed every tag.
        head = filtered.split("\n", 1)[0].rstrip("\r")
        sep = re.match(r"[\r\n]+", annotation.suffix)
        return head + (sep.group(0) if sep else "\n") + prose if head else prose
    return (trigger + ", " if trigger else "") + prose


class CropCaptioner:
    def __init__(self, config, cache_dir):
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.identity = model_identity(config) if config else None
        self.state = None
        self.generated = self.reused = 0

    def _generate(self, pixels, instruction):
        import torch
        from fizgig import captioners
        from fizgig.scripts import batch_caption
        if self.state is None:
            self.state = batch_caption._load_state_from_config(
                self.config, "cuda" if torch.cuda.is_available() else "cpu")
        desc = self.state.desc
        task = self.config.get("task") or desc.default_task
        request = captioners.CaptionRequest(task=task, instruction=instruction, max_new_tokens=160)
        result = self.state.captioner.caption(pixels, request)
        if not result.text or not result.text.strip():
            raise ValueError("Captioner returned no natural-language text")
        return captioners.finish(result)

    def caption(self, pixels, source, filtered, targets=(), trigger=""):
        if parse_annotation(source).kind == "tags":
            return filtered
        if not self.config:
            raise ValueError("No natural-language captioner configured in the Captions tab")
        instruction = PROMPT
        if targets:
            instruction += " Pay particular attention to these details if visible: " + ", ".join(sorted(targets)) + "."
        # Input is precisely the saved crop, not the original image.
        rgb = pixels.convert("RGB")
        key = hashlib.sha256(json.dumps([self.identity, source, filtered, trigger, instruction, rgb.size],
                                        sort_keys=True, ensure_ascii=False).encode("utf-8"))
        key.update(rgb.tobytes())
        path = self.cache_dir / (key.hexdigest() + ".json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("caption"), str) and data["caption"].strip():
                self.reused += 1
                return data["caption"]
        except (OSError, ValueError, AttributeError):
            pass
        result = compose(source, filtered, self._generate(rgb, instruction), trigger)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"caption": result}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        self.generated += 1
        return result

    def close(self):
        if self.state is not None:
            from fizgig.scripts import batch_caption
            batch_caption.free(self.state)
            self.state = None
