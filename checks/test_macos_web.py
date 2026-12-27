"""Exercise macOS browser setup and launch planning without an Apple GPU or a model download."""
import importlib.util
import json
import sys
import sysconfig
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from fizgig.anima.paths import split_paths
from fizgig.families.anima import ANIMA
from fizgig.families.macos import SUPPORTED_FAMILIES
from fizgig.families.registry import get
from fizgig.web import batch_plan, native_pick, oom, schema, server, studio


def _request(path, payload=None):
    handler = object.__new__(server.Handler)
    handler._host_ok = lambda: True
    handler._api_ok = lambda *a, **kw: True
    handler.headers = {"X-Fizgig-Token": server.TOKEN}
    handler.path = path
    handler._body = lambda: payload
    handler.json = lambda data, code=200, **kw: data
    return handler._get() if payload is None else handler._post()


@pytest.mark.parametrize("key", SUPPORTED_FAMILIES)
def test_mac_browser_preset_round_trip_and_training_plan(monkeypatch, tmp_path, key):
    desc = get(key)
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(server, "load_prefs", dict)
    monkeypatch.setattr(server, "load_state", dict)
    monkeypatch.setattr(server, "user_presets", lambda desc: [])
    monkeypatch.setattr(batch_plan, "preview", lambda *a, **kw: pytest.fail("probed CUDA VRAM"))
    monkeypatch.setattr(batch_plan, "line", lambda *a, **kw: pytest.fail("probed CUDA auto batch"))
    original = dict(desc.presets[0][1])
    data = schema.get_schema()
    assert data["mps"] and data["order"] == list(SUPPORTED_FAMILIES)
    family = next(f for f in data["families"] if f["key"] == desc.key)
    form = family["form"]
    rows = {r["key"]: r for s in form["sections"] for r in s["rows"]}
    assert rows["OPTIMIZER_TYPE"]["choices"] == ["adamw"]
    assert rows["BLOCKS_SWAP"]["choices"] == ["0"]
    assert "Auto" not in rows["BATCH_SIZE"]["choices"]
    presets = _request(f"/api/presets?family={desc.key}")["builtin"]
    assert presets == [p["name"] for p in form["presets"]]
    assert "Apple MPS" in family["prefs_title"]
    assert presets and rows["FAMILY_KIND"]["choices"] == ["Standard LoRA"]
    assert not {"SAMPLE_CHECKPOINT", "FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_ON", "FAMILY_PREVIEW_LOOK",
                "SAMPLE_REFERENCE", "FAMILY_EDIT_DIR"} & rows.keys()
    assert all(float(p["values"]["DATASET_MEGAPIXELS"]) <= 0.5 for p in form["presets"])
    defaults = {key: row["default"] for key, row in rows.items()}
    for name in reversed(presets):  # leave the Mac default selected for launch
        values = _request("/api/preset", {"name": name, "family": desc.key, "values": defaults})["values"]
        assert values["OPTIMIZER_TYPE"] == "adamw" and not values["OPTIMIZER_ARGS"]
        assert values["COMPILE_BLOCKS"] == "Off" and values["BLOCKS_SWAP"] == "0"
        assert not values["KREA2_AUTO_RECAPTION"] and values["BATCH_SIZE"] == "1"
        state = _request("/api/form/state", {"family": desc.key, "values": values})
        assert state["kind"] == "standard" and state["vram_plan"]["unavailable"]
        assert "KREA2_AUTO_RECAPTION" in state["hidden"]
    assert desc.presets[0][1] == original
    if key == "anima":
        assert "Anima Standard" in presets[0]
        assert any("Anima Character" in name for name in presets)
        assert int(values["NETWORK_DIM"]) == 16 and int(values["NETWORK_ALPHA"]) == 8
        assert int(values["MAX_TRAIN_EPOCHS"]) == 1 and float(values["LEARNING_RATE"]) == 1e-4
        assert values["DATASET_MEGAPIXELS"] == "0.5"

    # Start builds subprocess commands only. The checkpoint is never loaded.
    images = tmp_path / "photos"
    images.mkdir()
    Image.new("RGB", (512, 512), "blue").save(images / "blue.png")
    (images / "blue.txt").write_text("a blue square")
    saved = {f.pref_key: str(tmp_path / f"{f.pref_key}.safetensors") for f in desc.model_files}
    for path in saved.values():
        Path(path).touch()
    # Old preferences and draft values must not re-enable optional preview weights.
    saved.update(inference_int8="1", inference_blocks_to_swap="8")
    monkeypatch.setattr(server, "load_prefs", lambda: saved)
    values.update(SAMPLE_CHECKPOINT=True, FAMILY_TURBO_STRENGTH="1", FAMILY_PREVIEW_LOOK=True)
    expected = {f.pref_key for f in desc.model_files if f.role in ("dit", "text_encoder", "vae", "training_adapter")}
    assert set(family["model_keys"]) == expected
    _, _, plan = server._plan(desc.key, values, str(images))
    assert not plan.problems
    cmd = plan.stages[-1].cmd
    for flag, expected in (("--optimizer_type", "adamw"), ("--precision", "bf16"),
                           ("--compile_blocks", "off"), ("--sample_width", "512"), ("--sample_height", "512")):
        assert cmd[cmd.index(flag) + 1] == expected
    assert not {"--auto_recaption", "--blocks_to_swap", "--batch_size_auto"} & set(cmd)
    assert not {"--speed_lora", "--preview_checkpoint", "--preview_int8", "--look_lora"} & set(cmd)
    if desc.training_adapter:
        assert cmd[cmd.index("--training_adapter") + 1] == saved[desc.training_adapter]
    samples = {"turbo": "1", "checkpoint": True, "look": saved[desc.pref_for("dit")]}
    kw, settings, _, problems = studio.plan(desc, saved, server.pref_path, samples=samples)
    assert not problems
    assert (kw["device"], kw["precision"], kw["blocks_to_swap"]) == ("mps", "bf16", 0)
    assert not kw["speed_lora_path"] and not kw["use_checkpoint_sampling"] and not kw.get("look_lora_path")
    assert not settings or settings["turbo"] == "0"
    for role in ("dit", "vae", "text_encoder"):
        path = saved[desc.pref_for(role)]
        assert kw[f"{role}_path"] == path
        assert cmd[cmd.index(f"--{role}") + 1] == path
    if desc.edit_training:
        for override in ({"FAMILY_KIND": "edit"}, {"SAMPLE_REFERENCE": str(images / "blue.png")}):
            _, _, blocked = server._plan(desc.key, {**values, **override}, str(images))
            assert not blocked.stages and any("MPS" in p for p in blocked.problems)
        state = _request("/api/form/state", {"family": desc.key, "values": dict(values, SAMPLE_REFERENCE="old.png")})
        assert state["force"]["SAMPLE_REFERENCE"] == ""


def test_mac_studio_blocks_stale_settings(monkeypatch):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    send = Mock()
    monkeypatch.setattr(studio, "_send", send)
    studio.settings(turbo=True)
    send.assert_called_once_with({"cmd": "settings", "turbo": False})
    with pytest.raises(ValueError, match="reference images"):
        studio.render({"ref_image_path": "saved.png"})


@pytest.mark.parametrize("family", ["flux3", "moss_image"])
def test_prompt_helper_only_selects_bf16_on_mps(monkeypatch, tmp_path, family):
    from fizgig import user_data
    from fizgig.utils import hf_public
    from fizgig.web import helpers

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(user_data, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(helpers, "_remote", {})
    monkeypatch.setattr(helpers, "_srv", lambda: server)
    monkeypatch.setattr(server, "load_prefs", dict)
    monkeypatch.setattr(server, "update_prefs", Mock())
    desc = get(family)
    te = next(f for f in desc.model_files if f.role == "text_encoder")
    assert len(helpers._builds(desc, "text_encoder")) == 1
    fetch = Mock(return_value=str(tmp_path / Path(te.path).name))
    monkeypatch.setattr(hf_public, "download", fetch)
    helpers._light_text_encoder(family)
    fetch.assert_called_once_with(repo_id=te.repo, filename=te.path, local_dir=str(tmp_path))


@pytest.mark.parametrize("family", ["anima", "anima_29b"])
def test_offline_caption_tokenizers_follow_encoder_preferences(tmp_path, monkeypatch, family):
    from macos_anima_fixture import tokenizer_pair
    from tokenizers import Tokenizer

    from fizgig.utils import hf_cache

    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("FIZGIG_ANIMA_TOKENIZERS", raising=False)
    monkeypatch.delenv("FIZGIG_ANIMA_MODELS", raising=False)
    monkeypatch.setattr(server, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(server, "PREFS_FILE", str(tmp_path / "prefs.json"))
    monkeypatch.setattr(hf_cache, "from_pretrained_cache_first", lambda *a, **kw: pytest.fail("Unexpected Hub lookup"))

    def query(endpoint, **payload):
        return _request("/api/captions/" + endpoint, {"family": family, **payload})

    # The first encoder has its own local pair, outside the default model directory.
    # Switching Preferences while the server is running must also switch vocabularies.
    for name, count in (("first encoder", 2), ("second encoder", 1)):
        folder = tmp_path / name
        tokenizer_pair(folder)
        if count == 1:
            file = folder / "tokenizer/tokenizer.json"
            tokenizer = Tokenizer.from_file(str(file))
            tokenizer.add_tokens(["green square"])
            tokenizer.save(str(file))
        encoder = folder / "qwen.safetensors"
        encoder.touch()
        path = str(encoder.relative_to(tmp_path) if count == 2 else encoder)
        _request("/api/prefs", {"changes": {f"{family}_text_encoder": path}})
        assert query("caption_tokens", caption="a green square") == {"tokens": count + 1}
        assert query("tag_tokens", tags=["green square"]) == {"counts": {"green square": count}}
        assert query("trigger_check", trigger="a")["pieces"] == ["a"]


def test_anima_local_model_discovery_preserves_explicit_prefs(monkeypatch, tmp_path):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setenv("FIZGIG_ANIMA_MODELS", str(tmp_path))
    prefs = tmp_path / "prefs.json"
    monkeypatch.setattr(server, "PREFS_FILE", str(prefs))
    paths = split_paths(tmp_path / "split_files")
    for path in paths.values():
        path.parent.mkdir(parents=True)
        path.touch()
    assert all(server.load_prefs()[key] == str(path) for key, path in paths.items())
    larger = split_paths(tmp_path / "split_files", "anima_29b")
    assert not server.load_prefs().get("anima_29b_dit")
    larger["anima_29b_dit"].touch()
    assert all(server.load_prefs()[key] == str(path) for key, path in larger.items())
    custom = tmp_path / "chosen.safetensors"
    custom.touch()
    server.update_prefs({"anima_dit": str(custom)})
    assert server.load_prefs()["anima_dit"] == str(custom)
    assert "anima_vae" not in json.loads(prefs.read_text())
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "cuda")
    monkeypatch.setattr(server, "mps_requested", lambda: False)
    assert not server.load_prefs().get("anima_vae")


@pytest.mark.parametrize("key", ("anima", "qwen_image21", "moss_image", "flux3", "zimage_base"))
def test_mac_live_previews_use_base_and_ignore_cuda_overrides(monkeypatch, tmp_path, key):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    turbo = tmp_path / "turbo.safetensors"
    turbo.touch()
    monkeypatch.setattr(server, "load_prefs", lambda: {f.pref_key: str(turbo) for f in get(key).model_files})
    monkeypatch.setattr(server, "_run", {"proc": Mock(poll=Mock(return_value=None)),
                                         "family": key, "output_dir": str(tmp_path)})
    payload = {"on": True, "prompts": "blue", "steps": 20, "turbo": 1.0, "checkpoint": True, "look": True}
    assert _request("/api/run/sample_override", payload)["ok"]
    saved = json.loads((tmp_path / ".sample_override.json").read_text())
    assert saved["steps"] == 20 and not {"turbo", "checkpoint", "look"} & saved.keys()
    assert "MPS" in _request("/api/run/now", {"what": "reclaim"})["error"]


def test_non_mac_anima_keeps_original_options(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("FIZGIG_GPU_BACKEND", raising=False)
    data = schema.describe_family(ANIMA)
    assert "anima_turbo_dit" in data["model_keys"] and "anima_turbo_lora" in data["model_keys"]
    assert data["presets"][0]["values"]["OPTIMIZER_TYPE"] == "muon"
    assert any(p["values"].get("FAMILY_SLIDER") for p in data["presets"])


def test_mac_unified_memory_and_oom(monkeypatch):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(server, "_stats", dict(server._stats))
    monkeypatch.setattr(server.subprocess, "run", lambda *a, **kw: pytest.fail("queried nvidia-smi"))
    assert server.list_gpus() == []
    assert server.gpu_env({}, {"cuda_device": "1"}) == {"FIZGIG_GPU_BACKEND": "mps"}
    monkeypatch.setattr(server, "time", Mock(sleep=Mock(side_effect=StopIteration)))
    with pytest.raises(StopIteration):
        server._poll_stats_loop()
    assert server._stats["unified_memory"] and "MPS" in server._stats["device_name"]
    assert server._stats["vram"] == [0, 0]
    lines = []
    monkeypatch.setattr(server, "append_log", lines.append)
    watch = oom.Watch()
    watch.feed("RuntimeError: MPS backend out of memory (MPS allocated: 10 GB). Try running on CPU.")
    kind = oom.classify(1, watch)
    assert kind == "gpu"
    assert not server._oom_recover(kind, "Training", None)
    assert "batch size" in lines[0]


@pytest.mark.parametrize("framework", [None, "", "Python"])
def test_mac_picker_requires_framework_python(monkeypatch, framework):
    monkeypatch.setattr(native_pick, "_avail", None)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: framework if name == "PYTHONFRAMEWORK" else None)
    assert native_pick.available() is bool(framework)
    if not framework:
        monkeypatch.setattr(native_pick.subprocess, "run", lambda *a, **kw: pytest.fail("launched Tk"))
        assert native_pick.pick("", True) == {"unavailable": True}
        assert native_pick.pick("", False) == {"unavailable": True}


def test_anima_local_tokenizers_reach_mps_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setenv("FIZGIG_ANIMA_TOKENIZERS", str(tmp_path))
    popen = Mock()
    monkeypatch.setattr(server.subprocess, "Popen", popen)
    server._popen(["worker"])
    env = popen.call_args.kwargs["env"]
    assert env["FIZGIG_GPU_BACKEND"] == "mps" and env["FIZGIG_ANIMA_TOKENIZERS"] == str(tmp_path)
