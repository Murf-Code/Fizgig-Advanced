"""CPU checks of the internal CUDA evidence harness, not GPU qualification."""
import json

import pytest
import torch
import toml
from safetensors.torch import save_file

import fp16_training_qualification as harness


def test_manifest_cannot_override_owned_or_abbreviated_flags():
    assert harness.args_checked(["--precision", "int8", "--blocks_to_swap", "26"])
    for flag in ("--execution_precision", "--execution_precision=bf16",
                 "--fp16_qual", "--resume", "--output_d", "--max_train_epochs",
                 "--stage_dataset_config", "--finetune"):
        with pytest.raises(ValueError, match="cannot override"):
            harness.args_checked([flag])
    with pytest.raises(ValueError):
        harness.args_checked("not a list")


def test_smoke_config_caches_are_isolated(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    source = tmp_path / "source.toml"
    cfg = {"general": {}, "datasets": [
        {"image_directory": str(images), "cache_directory": str(tmp_path / "user-cache")}
    ]}
    source.write_text(toml.dumps(cfg), encoding="utf-8")
    target = tmp_path / "run"
    target.mkdir()
    dest = harness.isolate_config(source, target)
    assert toml.load(dest)["datasets"][0]["cache_directory"] == str(target / "cache-0")
    assert toml.load(source) == cfg
    cfg["general"]["holdout_file"] = str(tmp_path / "held.json")
    source.write_text(toml.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="holdout"):
        harness.isolate_config(source, target)


def test_state_requires_real_fp16_committed_updates(tmp_path):
    p = tmp_path / "state"
    p.mkdir()
    md = {"epoch": 1, "execution_precision": "fp16", "global_step": 4,
          "loss_scaler": {"committed_updates": 0, "overflow_updates": 4}}
    def write():
        (p / "training_state.json").write_text(json.dumps(md), encoding="utf-8")
    write()
    with pytest.raises(RuntimeError, match="No committed"):
        harness.state_info(p, 1)
    md["loss_scaler"]["committed_updates"] = 2
    write()
    with pytest.raises(RuntimeError, match="Missing resume artifact"):
        harness.state_info(p, 1)
    for name in ("lora.safetensors", "optimizer.pt", "rng.pt"):
        (p / name).touch()
    assert harness.state_info(p, 1)["committed_updates"] == 2
    md["execution_precision"] = "bf16"
    write()
    with pytest.raises(RuntimeError, match="precision"):
        harness.state_info(p, 1)


def test_adapter_checks_compare_tensors_not_metadata(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({"weight": torch.ones(2)}, str(a), metadata={"epoch": "1"})
    save_file({"weight": torch.ones(2)}, str(b), metadata={"epoch": "2"})
    assert harness.check_adapter(a)["tensor_count"] == 1
    assert not harness.changed_adapter(a, b)
    save_file({"weight": torch.zeros(2)}, str(b))
    assert harness.changed_adapter(a, b)
    save_file({"weight": torch.tensor([float("nan")])}, str(b))
    with pytest.raises(RuntimeError, match="Nonfinite"):
        harness.check_adapter(b)


def test_fp16_planner_does_not_reuse_bf16_estimates():
    from fizgig.web import batch_plan
    from fizgig.execution_preferences import PIN_KEY
    vals = {PIN_KEY: "fp16", "execution_precision": "bf16"}
    result, pending = batch_plan.preview(None, vals, {})
    assert result["unavailable"] and result["execution_precision"] == "fp16"
    assert "not yet calibrated" in result["reason"] and not pending
    note, pending = batch_plan.line(None, vals, {})
    assert "not yet calibrated" in note and not pending
    assert batch_plan.execution_preview_problem({PIN_KEY: "bf16"}) == ""
