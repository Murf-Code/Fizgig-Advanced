"""Anima file discovery, local-only tokenization and real execution of the browser launch plan."""

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import macos_e2e
import pytest
import torch
from macos_anima_fixture import prepare_anima, tokenizer_pair
from PIL import Image
from safetensors.torch import load_file

from fizgig.anima import driver, paths
from fizgig.families import cache, train, trigger_check
from fizgig.web import schema, server


@pytest.mark.parametrize("fallback", [None, "1"])
@pytest.mark.parametrize("source", ["--anima-root", "--dit", "--checkpoint"])
def test_full_anima_validation_settings(tmp_path, monkeypatch, fallback, source):
    """Inspect the real CLI's plan without invoking Metal or allocating full-size models."""
    models = tmp_path / "split files"
    split = paths.split_paths(models)
    for path in split.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    local = tmp_path / "local Diffusers"
    tokenizer_pair(local)
    args = ["macos_e2e.py", "--tokenizers", str(local), "--output", str(tmp_path)]
    if source == "--anima-root":
        args.extend([source, str(models)])
    else:
        args.extend(["--family", "anima", source, str(split["anima_dit"]),
                     "--text-encoder", str(split["anima_text_encoder"]), "--vae", str(split["anima_vae"])])
    monkeypatch.setattr(sys, "argv", args)

    class StopBeforeDeviceCheck(Exception):
        pass

    def inspect_settings(root, files, target, report, stage):
        assert files == {key: str(path.resolve()) for key, path in split.items()}
        assert report["weights"] == {key: path.name for key, path in split.items()}
        assert os.environ["FIZGIG_ANIMA_TOKENIZERS"] == str(local.resolve())
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert target == "mps"
        assert report["model"] == "full" and report["family"] == "anima"
        assert report["training_side"] == 704 and report["batch_size"] == 1
        assert report["training"] == {
            "network_dim": 16, "network_alpha": 8, "learning_rate": 1e-4, "optimizer_type": "adamw",
            "precision": "bf16", "blocks_to_swap": 0, "gradient_checkpointing": True,
        }
        assert report["mps_fallback"] == (fallback or "0") == os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]
        raise StopBeforeDeviceCheck

    monkeypatch.setattr(macos_e2e, "run", inspect_settings)
    with patch.dict(os.environ):
        if fallback is None:
            os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
        else:
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = fallback
        with pytest.raises(StopBeforeDeviceCheck):
            macos_e2e.main()
    report = json.loads(next(tmp_path.glob("anima-*/report.json")).read_text())
    assert report["status"] == "failed" and report["error_type"] == "StopBeforeDeviceCheck"


def test_anima_validation_rejects_ambiguous_dit(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "macos_e2e.py", "--family", "anima", "--checkpoint", "a.safetensors", "--dit", "b.safetensors",
    ])
    with patch.dict(os.environ), pytest.raises(SystemExit) as err:
        macos_e2e.main()
    assert err.value.code == 2
    assert "either --dit or --checkpoint" in capsys.readouterr().err


def test_native_mac_tokenizers_before_backend_setup(monkeypatch, tmp_path):
    # Validation resolves tokenizers before the worker backend is configured.
    for name in ("FIZGIG_GPU_BACKEND", "FIZGIG_ANIMA_MODELS", "FIZGIG_ANIMA_TOKENIZERS"):
        monkeypatch.delenv(name, raising=False)
    models = tmp_path / "models"
    monkeypatch.setattr(paths, "model_root", lambda: models)
    sibling = models / "training/anima-base-v1.0"
    tokenizer_pair(sibling)
    encoder = tmp_path / "custom/text_encoders/encoder.safetensors"
    monkeypatch.setattr(sys, "platform", "linux")
    assert paths.tokenizer_root(encoder) is None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert paths.tokenizer_root(encoder) == sibling
    local = encoder.parent.parent
    tokenizer_pair(local)
    assert paths.tokenizer_root(encoder) == local
    monkeypatch.setenv("FIZGIG_ANIMA_TOKENIZERS", str(sibling))
    assert paths.tokenizer_root(encoder) == sibling


def test_local_pair_precedes_hub(monkeypatch, tmp_path):
    from fizgig.utils import hf_cache

    def no_hub(*args, **kwargs):
        pytest.fail("Unexpected model download")

    monkeypatch.setattr(hf_cache, "cached_file", no_hub)
    monkeypatch.setattr(hf_cache, "from_pretrained_cache_first", no_hub)
    root = tmp_path / "my models"
    local = root / "training/anima-base-v1.0"
    tokenizer_pair(local)
    monkeypatch.setenv("FIZGIG_ANIMA_TOKENIZERS", str(local))
    tok, t5 = driver._tokenizers()
    assert trigger_check.fast_tokenizer("anima")("green").input_ids == [4]
    assert trigger_check.fast_tokenizer("anima_29b")("green").input_ids == [4]
    assert tok("green").input_ids == [4]
    assert t5("green").input_ids == [5, 1]
    monkeypatch.delenv("FIZGIG_ANIMA_TOKENIZERS")
    (local / "tokenizer/tokenizer_config.json").unlink()
    tok, t5 = driver._tokenizers(root / "text_encoders/qwen_3_06b_base.safetensors")
    assert tok("green").input_ids == [4] and t5("green").input_ids == [5, 1]
    monkeypatch.setenv("FIZGIG_ANIMA_TOKENIZERS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="t5_tokenizer"):
        driver._tokenizers()


def test_anima_browser_commands_execute(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("FIZGIG_ANIMA_TOKENIZERS", raising=False)
    monkeypatch.setattr(server, "DATASET_DIR", str(tmp_path / "dataset"))
    monkeypatch.setattr(server, "load_state", dict)
    monkeypatch.setattr(server, "load_prefs", lambda: {"cache_dir": str(tmp_path / "cache")})
    images = tmp_path / "training images"
    images.mkdir()
    Image.new("RGB", (256, 256), "green").save(images / "square.png")
    (images / "square.txt").write_text("a green square")
    out = tmp_path / "output"
    family = next(f for f in schema.get_schema()["families"] if f["key"] == "anima")
    values = {r["key"]: r["default"] for s in family["form"]["sections"] for r in s["rows"]}
    values.update(family["form"]["presets"][0]["values"])
    values.update(MAX_TRAIN_EPOCHS="1", LORA_OUTPUT_DIR=str(out), LORA_NAME="example",
                  DATASET_MEGAPIXELS="0.25", SAMPLE_WIDTH="256", SAMPLE_HEIGHT="256", SAMPLE_PROMPT="green",
                  SAMPLE_STEPS="2", SAMPLE_EVERY_N_EPOCHS="1")
    if not torch.backends.mps.is_available():
        monkeypatch.setattr(train, "default_device", lambda: "cpu")
        monkeypatch.setattr(cache, "default_device", lambda **kw: "cpu")
    with ExitStack() as stack:
        models, tokenizers = prepare_anima(stack, tmp_path / "models")
        assert paths.tokenizer_root(models["anima_text_encoder"]) == tokenizers
        _, _, plan = server._plan("anima", values, str(images), models=models)
        assert not plan.problems and len(plan.stages) == 3
        for directory in plan.dirs:
            Path(directory).mkdir(exist_ok=True, parents=True)
        for file, content in plan.files:
            Path(file).parent.mkdir(exist_ok=True, parents=True)
            Path(file).write_text(content, encoding="utf-8")
        for stage in plan.stages:
            monkeypatch.setattr(sys, "argv", stage.cmd[1:])
            if "--stage" in stage.cmd:
                cache.main()
            else:
                train.main()
        weights = load_file(next(out.glob("*.safetensors")))
        assert all(torch.isfinite(t).all() for t in weights.values())
        assert sum(k.endswith("lora_up.weight") and bool(t.any()) for k, t in weights.items()) > 0
        assert list((out / "sample").glob("*.png"))


@pytest.mark.parametrize("family,adapter", [
    ("anima_29b", False), ("zimage", True), ("zimage_base", False),
    ("flux3", False), ("qwen_image21", True), ("moss_image", False),
])
def test_full_image_validation_paths(family, adapter, tmp_path, monkeypatch):
    args = ["macos_e2e.py", "--family", family, "--output", str(tmp_path)]
    if family == "anima_29b":
        files = paths.split_paths(tmp_path, family)
        args.extend(["--anima-root", str(tmp_path), "--tokenizers", str(tmp_path)])
        tokenizer_pair(tmp_path)
        assert files["anima_29b_dit"].name == "Anima-2.9B-preview-v1.safetensors"
    else:
        files = {key: tmp_path / f"{key}.safetensors" for key in ("dit", "text_encoder", "vae")}
        if adapter:
            files["training_adapter"] = tmp_path / "adapter.safetensors"
        for key, path in files.items():
            args.extend(["--" + key.replace("_", "-"), str(path)])
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(sys, "argv", args)

    def inspect_settings(root, selected, target, report, stage):
        assert selected == {key: str(path) for key, path in files.items()}
        assert report["family"] == family and report["training_side"] == 512
        assert target == "mps" and report["mps_fallback"] == "0"
        raise StopIteration

    monkeypatch.setattr(macos_e2e, "run", inspect_settings)
    with patch.dict(os.environ):
        os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
        with pytest.raises(StopIteration):
            macos_e2e.main()
        if adapter:
            del args[-2:]
            with pytest.raises(SystemExit) as err:
                macos_e2e.main()
            assert err.value.code == 2
