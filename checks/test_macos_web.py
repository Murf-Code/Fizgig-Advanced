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
from fizgig.families.sdxl import SDXL
from fizgig.web import batch_plan, native_pick, oom, schema, server


def _request(path, payload=None):
    handler = object.__new__(server.Handler)
    handler._host_ok = lambda: True
    handler._api_ok = lambda *a, **kw: True
    handler.headers = {"X-Fizgig-Token": server.TOKEN}
    handler.path = path
    handler._body = lambda: payload
    handler.json = lambda data, code=200, **kw: data
    return handler._get() if payload is None else handler._post()


@pytest.mark.parametrize("desc, ranks", [(ANIMA, [16, 16, 32]), (SDXL, [16, 32])])
def test_mac_browser_preset_round_trip_and_training_plan(monkeypatch, tmp_path, desc, ranks):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    monkeypatch.setattr(server, "load_prefs", dict)
    monkeypatch.setattr(server, "load_state", dict)
    monkeypatch.setattr(server, "user_presets", lambda desc: [])
    monkeypatch.setattr(batch_plan, "preview", lambda *a, **kw: pytest.fail("probed CUDA VRAM"))
    monkeypatch.setattr(batch_plan, "line", lambda *a, **kw: pytest.fail("probed CUDA auto batch"))
    original = dict(desc.presets[0][1])
    data = schema.get_schema()
    assert data["mps"] and data["order"] == ["anima", "sdxl"]
    family = next(f for f in data["families"] if f["key"] == desc.key)
    form = family["form"]
    rows = {r["key"]: r for s in form["sections"] for r in s["rows"]}
    assert rows["OPTIMIZER_TYPE"]["choices"] == ["adamw"]
    assert rows["BLOCKS_SWAP"]["choices"] == ["0"]
    assert "Auto" not in rows["BATCH_SIZE"]["choices"]
    presets = _request(f"/api/presets?family={desc.key}")["builtin"]
    assert presets == [p["name"] for p in form["presets"]]
    assert [p["values"]["NETWORK_DIM"] for p in form["presets"]] == ranks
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

    # Start builds subprocess commands only. The checkpoint is never loaded.
    images = tmp_path / "photos"
    images.mkdir()
    Image.new("RGB", (512, 512), "blue").save(images / "blue.png")
    (images / "blue.txt").write_text("a blue square")
    models = {f.pref_key: str(tmp_path / f"{f.pref_key}.safetensors") for f in desc.model_files if f.required}
    for path in models.values():
        Path(path).touch()
    if desc is ANIMA:
        assert set(family["model_keys"]) == set(models)
        assert "SAMPLE_CHECKPOINT" not in rows and "FAMILY_TURBO_STRENGTH" not in rows
        # Saved CUDA preview settings must not add a second checkpoint or Turbo LoRA.
        monkeypatch.setattr(server, "load_prefs", lambda: {
            "anima_turbo_dit": models["anima_dit"], "anima_turbo_lora": models["anima_dit"], "inference_int8": "1"})
        values.update(SAMPLE_CHECKPOINT=True, FAMILY_TURBO_STRENGTH="1")
    _, _, plan = server._plan(desc.key, values, str(images), models=models)
    assert not plan.problems
    cmd = plan.stages[-1].cmd
    for flag, expected in (("--optimizer_type", "adamw"), ("--precision", "bf16"),
                           ("--compile_blocks", "off"), ("--sample_width", "512"), ("--sample_height", "512")):
        assert cmd[cmd.index(flag) + 1] == expected
    assert "--auto_recaption" not in cmd
    if desc is ANIMA:
        assert "--speed_lora" not in cmd and "--preview_checkpoint" not in cmd and "--preview_int8" not in cmd
        for flag, path in (("--dit", "anima_dit"), ("--text_encoder", "anima_text_encoder"), ("--vae", "anima_vae")):
            assert cmd[cmd.index(flag) + 1] == models[path]
        for stage, path in zip(plan.stages, ["anima_vae", "anima_text_encoder"]):
            assert stage.cmd[stage.cmd.index("--model") + 1] == models[path]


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
    custom = tmp_path / "chosen.safetensors"
    custom.touch()
    server.update_prefs({"anima_dit": str(custom)})
    assert server.load_prefs()["anima_dit"] == str(custom)
    assert "anima_vae" not in json.loads(prefs.read_text())
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "cuda")
    monkeypatch.setattr(server, "mps_requested", lambda: False)
    assert not server.load_prefs().get("anima_vae")


def test_mac_live_previews_use_base_and_ignore_cuda_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("FIZGIG_GPU_BACKEND", "mps")
    turbo = tmp_path / "turbo.safetensors"
    turbo.touch()
    monkeypatch.setattr(server, "load_prefs", lambda: {"anima_turbo_dit": str(turbo)})
    monkeypatch.setattr(server, "_run", {"proc": Mock(poll=Mock(return_value=None)),
                                         "family": "anima", "output_dir": str(tmp_path)})
    payload = {"on": True, "prompts": "blue", "steps": 20, "turbo": 1.0, "checkpoint": True}
    assert _request("/api/run/sample_override", payload)["ok"]
    saved = json.loads((tmp_path / ".sample_override.json").read_text())
    assert saved["steps"] == 20 and "turbo" not in saved and "checkpoint" not in saved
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
