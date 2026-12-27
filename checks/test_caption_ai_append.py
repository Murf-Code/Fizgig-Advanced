"""Regression coverage for Auto-Captioner append and prompt forwarding."""
from fizgig.scripts.batch_caption import merge_caption, request_for
from fizgig import captioners


def test_append_tags_preserves_old_and_deduplicates():
    assert merge_caption("ohwx, blue eyes, cat", "ohwx, BLUE_EYES, dog, Dog", "tags", "ohwx") == "ohwx, blue eyes, cat, dog"
    assert merge_caption("cat", "cat", "tags") == "cat"
    assert merge_caption("", "ohwx, cat", "tags", "ohwx") == "ohwx, cat"


def test_append_natural_preserves_caption_and_trigger():
    assert merge_caption("ohwx, A cat sits.", "ohwx, The cat looks left.", "natural", "ohwx") == "ohwx, A cat sits.\nThe cat looks left."
    assert merge_caption("A cat sits.", "A cat sits.", "natural") == "A cat sits."


def test_request_carries_system_and_user_prompt():
    request, why = request_for(captioners.get("qwen3vl"), {"instruction": "Return tags.", "system_prompt": "You are a tagger."})
    assert not why
    assert request.instruction == "Return tags."
    assert request.system_prompt == "You are a tagger."


def test_append_both_directions_keeps_tag_line_first():
    assert merge_caption("cat, blue eyes", "A cat sits. It looks left.", "natural") == "cat, blue eyes\nA cat sits. It looks left."
    assert merge_caption("A cat sits. It looks left.", "cat, blue eyes", "tags") == "cat, blue eyes\nA cat sits. It looks left."
    assert merge_caption("cat, blue eyes\nA cat sits. It looks left.", "CAT, green eyes", "tags") == "cat, blue eyes, green eyes\nA cat sits. It looks left."
    assert merge_caption("ohwx, A cat sits.", "ohwx, cat, blue eyes", "tags", "ohwx") == "ohwx, cat, blue eyes\nA cat sits."
    assert merge_caption("cat; blue eyes\nA cat sits.", "CAT, dog", "tags", delimiter=";") == "cat; blue eyes; dog\nA cat sits."


def test_full_caption_token_count_uses_whole_caption(monkeypatch):
    from fizgig.families import trigger_check
    seen = []
    family = next(iter(trigger_check._SPECS))
    def tokenize(text, **kw):
        seen.append((text, kw))
        return {"input_ids": [1, 2, 3]}
    monkeypatch.setattr(trigger_check, "_tokenizer", lambda name, text_encoder=None: tokenize)
    assert trigger_check.count_caption_tokens(family, "cat, blue eyes") == 3
    assert seen == [("cat, blue eyes", {"add_special_tokens": False})]
    assert trigger_check.count_caption_tokens(family, "") == 0


def _make_clip(tmp_path, count=24):
    import numpy as np
    import pytest

    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "video.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (640, 480))
    if not out.isOpened():
        pytest.skip("OpenCV MP4 writer unavailable")
    try:
        for i in range(count):
            out.write(np.full((480, 640, 3), 10 * i, np.uint8))
    finally:
        out.release()
    return path


def test_qwen_job_samples_clip_and_writes_caption_including_trigger(tmp_path, capsys):
    from pathlib import Path
    from fizgig.scripts import batch_caption as bc

    clip = _make_clip(tmp_path)
    job_list = tmp_path / "paths.txt"
    job_list.write_text(clip, encoding="utf-8")
    seen = []

    class Record:
        def caption(self, images, request):
            seen.append((images, request))
            return captioners.CaptionResult(text="Running fast.")

    state = bc.CaptionState(captioners.get("qwen3vl"), Record(), include_video=True)
    for n in (4, 8):
        bc._run_job(state, {"list_file": str(job_list), "instruction": "Describe it.", "clip_frames": n,
                            "system_prompt": "Use plain sentences.", "trigger": "clipx"})
        frames, request = seen[-1]
        assert len(frames) == n
        assert all(f.mode == "RGB" for f in frames)
        assert sum(f.width * f.height for f in frames) <= 1024 * 1024
        shades = [f.getpixel((0, 0))[0] for f in frames]
        assert sorted(set(shades)) == shades and shades[0] < 40 and shades[-1] > 190
        assert "chronological order" in request.instruction and request.instruction.endswith("Describe it.")
        assert request.system_prompt == "Use plain sentences."
    assert Path(clip).with_suffix(".txt").read_text() == "clipx, Running fast."
    assert "OK: video.mp4" in capsys.readouterr().out
    assert len(bc.clip_frames(_make_clip(tmp_path, count=3), 8)) == 3


def test_default_images_other_models_and_malformed_jobs_keep_single_frame(monkeypatch):
    from fizgig.scripts import batch_caption as bc

    monkeypatch.setattr(bc, "picture", lambda path: ("original", path))
    def stray_multi(*args):
        raise AssertionError("Multi-frame decoder should not be called")
    monkeypatch.setattr(bc, "clip_frames", stray_multi)
    req = captioners.CaptionRequest(instruction="Describe the picture.")
    class Record:
        def caption(self, image, request):
            assert image[0] == "original" and request is req
            return captioners.CaptionResult(text="An image.")

    for key, clips, path, job in [
        ("qwen3vl", True, "p.mp4", {}), ("qwen3vl", True, "p.mp4", {"clip_frames": 1}),
        ("qwen3vl", True, "p.png", {"clip_frames": 8}),
        ("qwen3vl", False, "p.mp4", {"clip_frames": 8}),
        ("qwen3vl", True, "p.mp4", {"clip_frames": [8]}),
        ("qwen3vl", True, "p.mp4", {"clip_frames": 99}),
        ("florence2_base", True, "p.mp4", {"clip_frames": 8}),
    ]:
        assert bc.caption_file(bc.CaptionState(captioners.get(key), Record(), clips), path, req, job) == "An image."


def test_workbench_serializes_clip_frames_for_batch_and_single_selection(tmp_path, monkeypatch):
    import io
    import json
    import threading
    from types import SimpleNamespace
    from fizgig.web import captions

    clip = tmp_path / "sample.mp4"
    clip.touch()
    (tmp_path / "photo.jpg").touch()
    jobdir = tmp_path / "jobs"
    monkeypatch.setattr(captions, "JOB_DIR", str(jobdir))
    monkeypatch.setattr(captions, "_review_locked", lambda path: False)
    monkeypatch.setattr(captions, "_busy", lambda: False)
    monkeypatch.setattr(captions, "_log", lambda text: None)
    monkeypatch.setattr(captions, "unload", lambda: captions._st.update(proc=None))
    monkeypatch.setattr(captions, "_popen", lambda *args, **kwargs:
                        SimpleNamespace(poll=lambda: None, stdin=io.StringIO()))
    class Inline:
        def __init__(self, target, **kwargs):
            self.target = target
        def start(self):
            if self.target is captions._reader:
                captions._st["ready"].set()
            else:
                self.target()
    monkeypatch.setattr(threading, "Thread", Inline)
    monkeypatch.setattr(captions, "_st", dict(captions._st, proc=None))
    for model, clips, only, count, expected in [
        ("qwen3vl", True, None, 4, 4),
        ("qwen3vl", True, [str(clip)], "8", 8),
        ("qwen3vl", True, None, "not an integer", None),
        ("qwen3vl", False, None, 8, None),
        ("florence2_base", True, [str(clip)], 4, None),
    ]:
        captions.ai_captions({}, "model.safetensors", str(tmp_path), model, "", "Describe it.",
                             120, "", True, clips, only=only, clip_frames=count)
        assert json.loads((jobdir / "job.json").read_text()).get("clip_frames") == expected
        assert captions._st["proc"].stdin.getvalue().splitlines()[-1] == f"RUN {jobdir / 'job.json'}"


def test_qwen_processes_frames_in_one_user_turn():
    from types import SimpleNamespace
    import pytest
    import torch

    pytest.importorskip("transformers")
    from PIL import Image
    from fizgig.krea2.embedder import generate_caption

    class Inputs(dict):
        def to(self, device):
            return self

    seen = {}
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            return "prompt"
        def __call__(self, text, images, **kwargs):
            seen["images"] = images
            return Inputs(input_ids=torch.ones((1, 2), dtype=torch.long))
        def batch_decode(self, out, **kwargs):
            assert out.shape == (1, 3)
            return ["Moves right."]

    capped = []
    def cap_image(image, megapixels):
        capped.append(megapixels)
        return image

    model = SimpleNamespace(device="cpu", generate=lambda **kwargs: torch.ones((1, 5), dtype=torch.long))
    encoder = SimpleNamespace(qwen=model, _get_image_processor=Processor, _cap_image=cap_image)
    frames = [Image.new("RGB", (64, 64), n) for n in range(8)]
    for source, expected in [(frames, frames), (frames[0], frames[:1])]:
        capped.clear()
        assert generate_caption(encoder, source, instruction="Caption it.", system_prompt="Role.", seed=42) == "Moves right."
        assert seen["images"] == expected
        assert [m["role"] for m in seen["messages"]] == ["system", "user"]
        assert [c["type"] for c in seen["messages"][-1]["content"]] == ["image"] * len(expected) + ["text"]
        assert capped == [1 / len(expected)] * len(expected)
