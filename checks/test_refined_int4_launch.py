"""Exercise the ordinary web form and launch command, not a research monkeypatch."""
import os

import pytest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.krea2 import refined_int4_archive as archive


@pytest.fixture
def setup(tmp_path, monkeypatch):
    desc = get("krea2")
    packed = tmp_path / "locked archive.safetensors"
    packed.write_bytes(b"fixture")
    monkeypatch.setattr(archive, "ARCHIVE_BYTES", packed.stat().st_size)
    raw = tmp_path / "raw.safetensors"
    raw.write_bytes(b"raw")
    values = {**form.DEFAULTS, "FAMILY_PRECISION": "Refined INT4",
              "BLOCKS_SWAP": "26", "KREA2_TRAINING_METHOD": "Global replay",
              "KREA2_SELECTIVE_BLOCK_CHECK": False, "BATCH_SIZE": "1",
              "OPTIMIZER_TYPE": "muon_me", "OPTIMIZER_ARGS": "",
              "NETWORK_DIM": "32", "NETWORK_ALPHA": "32", "NETWORK_TYPE": "LoRA (standard)",
              "LEARNING_RATE": ".00045", "MAX_TRAIN_EPOCHS": "1",
              "SAVE_EVERY_N_EPOCHS": "1", "SEED": "42",
              "DATASET_MEGAPIXELS": "1.0", "DATASET_CONFIG": str(tmp_path/"dataset.toml"),
              "LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "qualification",
              "SAMPLE_ENABLED": False}
    def inputs(**changes):
        return form.inputs(desc, {**values, **changes},
                           models={"krea2_raw_dit": str(raw), "krea2_refined_int4": str(packed)},
                           python="python", repo_dir=str(tmp_path), image_folder=str(tmp_path),
                           cache_root=str(tmp_path), samples_dir=str(tmp_path),
                           vram_reclaim={"auto_reclaim_vram": "0"})
    return desc, packed, inputs


def test_refined_manual_form_command_and_native_auto(setup):
    desc, packed, inputs = setup
    row = next(r for s in form.form(desc)["sections"] for r in s["rows"]
               if r.get("key") == "FAMILY_PRECISION")
    assert "Refined INT4" in row["choices"]
    assert "krea2_refined_int4" in form.model_keys(desc)
    mf = next(f for f in desc.model_files if f.pref_key == "krea2_refined_int4")
    assert not mf.required and not mf.repo and not mf.bulk_fetch
    assert "refined_int4" not in desc.auto_precisions
    st = inputs()
    assert launch.precision_problems(desc, st) == []
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--precision")+1] == "refined_int4"
    assert cmd[cmd.index("--refined_int4_archive")+1] == os.path.abspath(packed)
    assert cmd[cmd.index("--blocks_to_swap")+1] == "26"
    assert "--no-auto_reclaim_vram" in cmd and "training_method=global_replay" in cmd
    auto = launch.train_command(desc, inputs(FAMILY_PRECISION=launch.PRECISION_LABELS["auto"]),
                                launch.LaunchPlan())
    assert auto[auto.index("--precision")+1] == "auto"
    assert "--refined_int4_archive" not in auto


@pytest.mark.parametrize("changes", [
    {"BLOCKS_SWAP": "Auto (detect from GPU)"},
    {"KREA2_TRAINING_METHOD": "Standard"},
    {"KREA2_SELECTIVE_BLOCK_CHECK": True},
    {"OPTIMIZER_TYPE": "adamw"},
    {"BATCH_SIZE": "2"},
    {"NETWORK_DIM": "128", "NETWORK_ALPHA": "128"},
    {"DATASET_MEGAPIXELS": "2.0"},
])
def test_refined_incompatible_form_is_rejected(setup, changes):
    desc, packed, inputs = setup
    assert launch.precision_problems(desc, inputs(**changes))


def test_refined_missing_archive_is_rejected(setup):
    desc, packed, inputs = setup
    packed.unlink()
    assert any("missing" in p.lower() for p in launch.precision_problems(desc, inputs()))


def test_explicit_refined_on_unsupported_family():
    from types import SimpleNamespace
    desc = SimpleNamespace(precisions=("bf16","int8"), precision_labels={}, display_name="Other")
    with pytest.raises(ValueError, match="does not support"):
        launch.precision_key(desc, "Refined INT4")
    assert launch.precision_key(desc, "") == "auto"
    assert launch.precision_problems(desc, {"FAMILY_PRECISION": "Refined INT4"})
