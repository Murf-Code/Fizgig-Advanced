from PIL import Image

from fizgig.dataset.crop_recaption import CropCaptioner, compose, select_model


def test_model_selection(tmp_path):
    qwen = tmp_path / "encoder.safetensors"
    qwen.touch()
    assert select_model(None, qwen)["captioner"] == "qwen3vl"
    florence = {"captioner": "florence2_base"}
    assert select_model(florence, qwen) == florence
    assert select_model({"backend": "tagger"}, qwen)["captioner"] == "qwen3vl"
    assert select_model({"backend": "tagger"}, "") is None


def test_compose_formats():
    prose = "A wolf stands in a forest."
    assert compose(prose, "wolf, eyes", "A close-up of blue eyes.") == "A close-up of blue eyes."
    assert compose("wolf, blue eyes", "wolf", "unused") == "wolf"
    assert compose("wolf, blue eyes\n\n" + prose, "wolf\n\n" + prose,
                   "Blue eyes are visible.") == "wolf\n\nBlue eyes are visible."
    assert compose("ohwx, " + prose, "wolf", "Blue eyes are visible.", "ohwx") == "ohwx, Blue eyes are visible."


def test_cache_uses_pixels_source_prompt_and_model(tmp_path, monkeypatch):
    model = tmp_path / "encoder.safetensors"
    model.touch()
    cache = tmp_path / "cache"
    cfg = {"captioner": "qwen3vl", "files": {"path": str(model)}}
    calls = []
    def generate(self, pixels, prompt):
        calls.append((pixels.size, prompt))
        return "A close-up of blue eyes."
    monkeypatch.setattr(CropCaptioner, "_generate", generate)
    worker = CropCaptioner(cfg, cache)
    rgb = Image.new("RGB", (16, 16), "blue")
    source = "A wolf stands in a forest."
    assert worker.caption(rgb, source, source) == "A close-up of blue eyes."
    assert worker.caption(rgb, "wolf, blue eyes", "wolf") == "wolf"
    assert len(calls) == 1
    worker = CropCaptioner(cfg, cache)
    worker.caption(rgb, source, source)
    assert len(calls) == 1 and worker.reused == 1
    worker.caption(rgb, source, source, ["blue eyes"])
    worker.caption(Image.new("RGB", (16, 16), "red"), source, source)
    assert len(calls) == 3
    model.write_bytes(b"changed")
    CropCaptioner(cfg, cache).caption(rgb, source, source)
    assert len(calls) == 4
