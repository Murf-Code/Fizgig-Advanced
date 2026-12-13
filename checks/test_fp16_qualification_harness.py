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
    from fizgig.families.registry import get
    assert batch_plan.execution_preview_problem(vals, get("krea2")) == ""


def test_fp16_reference_memory_history_isolated():
    from fizgig.families.vram_plan import recipe_key, fp16_reference_terms
    run = {"network_type": "lora", "network_dim": 32, "optimizer_type": "muon_me"}
    def key(mode):
        return recipe_key("krea2", "int8", {**run, **mode}, [],
                          megapixels=1., pictures=1, swap=26)
    assert key({}) == key({"execution_precision": "bf16"})
    assert key({"execution_precision": "fp16"}) != key({})
    assert fp16_reference_terms(run, 1., 1) == []
    def allowance(mp, batch, **extra):
        return sum(v for _, v in fp16_reference_terms(
            {**run, "execution_precision": "fp16"}, mp, batch, **extra))
    assert allowance(.25, 1) < allowance(1., 1) < allowance(1., 2)
    assert allowance(1., 1, previews=True) > allowance(1., 1)


@pytest.mark.parametrize("precision,swap", [("bf16", 26), ("int8", 22), ("nf4", 0),
                                           ("refined_int4", 26), ("auto", -1)])
@pytest.mark.parametrize("batch", [1, 2])
def test_krea_fp16_shared_memory_plan(tmp_path, monkeypatch, precision, swap, batch):
    from fizgig.families import vram_plan, quant, hardware_plan
    from fizgig.families.registry import get
    from fizgig.krea2 import refined_int4_archive

    desc = get("krea2")
    driver = desc.load_driver()
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144),
              "attn.wv": (1536,6144), "attn.gate": (6144,6144),
              "attn.wo": (6144,6144), "mlp.up": (16384,6144),
              "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    model = tmp_path / "header.safetensors"
    model.write_bytes(b"test")
    # Mock header/telemetry only; run the real candidate and memory formulas.
    monkeypatch.setattr(vram_plan, "target_inventory", lambda *a, **k: inventory)
    monkeypatch.setattr(vram_plan.os.path, "getsize", lambda p: int(24.48 * 2**30))
    monkeypatch.setattr(quant, "card_gb", lambda: 24.)
    monkeypatch.setattr(quant, "pin_swap_requested", lambda: False)
    monkeypatch.setattr(driver, "precision_problem", lambda *a: "")
    monkeypatch.setattr(refined_int4_archive, "auto_device_supported", lambda: True)
    monkeypatch.setattr(hardware_plan, "host_memory_snapshot",
                        lambda: {"host_total_gib": 64., "host_available_gib": 48.})
    run = {"dit_path": str(model), "network_type": "lora", "network_dim": 32,
           "optimizer_type": "muon_me", "ema_decay": .98,
           "global_replay": precision in ("int8", "refined_int4"),
           "estimate_without_archive": True, "compile_blocks": "off"}
    def plan(mode, mp):
        return vram_plan.shared_plan(desc, driver, precision, swap,
            run={**run, "execution_precision": mode}, megapixels=mp,
            pictures=batch, free_gb=22., card_gb=24., margin_gb=.3,
            previews=True, use_history=False)
    ref = plan("bf16", 1.)
    actual = plan("fp16", 1.)
    assert actual["precision"] != "auto" and actual["swap"] >= 0
    assert actual["peak_gb"] is not None
    assert actual["total_gb"] == pytest.approx(actual["peak_gb"] + .3)
    assert actual["reference_only"] and actual["provisional"]
    assert actual["measured_phase_reference"] is None
    assert actual["phase_estimate_source"] == "fp16_bf16_reference"
    assert actual["display_peak_gb"] == actual["peak_gb"]
    assert actual["history_keys"][actual["precision"]] != ref["history_keys"][actual["precision"]]
    assert any("FP16 provisional workspace" == row[0] for row in actual["breakdown"])
    if precision != "auto":
        assert actual["peak_gb"] >= ref["peak_gb"]
    assert hardware_plan.enforce_launch_assessment(actual, advisory_estimates=True) in (
        "estimated_fit", "estimate_warning")

