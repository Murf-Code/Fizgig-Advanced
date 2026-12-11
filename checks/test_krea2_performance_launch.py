"""Training form, launcher and shared budgets for opt-in Krea 2 ports."""
import sys

import pytest

from fizgig.families import form, launch, vram_plan
from fizgig.families.registry import get
from fizgig.web import batch_plan

K2 = get("krea2")
GQA = "KREA2_NATIVE_GQA"
MASK = "KREA2_BACKGROUND_KEPT"


def _inputs(values, folder):
    return form.inputs(K2, values, models={}, python=sys.executable, repo_dir=str(folder),
                       image_folder=str(folder), cache_root=str(folder), samples_dir=str(folder))


def _tokens(values, folder):
    return launch.option_tokens(K2, _inputs(values, folder))[0]


def test_controls_live_in_correct_cards_and_never_change_defaults(tmp_path):
    sections = {s["id"]: {r["key"] for r in s["rows"]} for s in form.form(K2)["sections"]}
    assert GQA in next(keys for keys in sections.values() if "COMPILE_BLOCKS" in keys)
    assert MASK in sections["masks"]
    assert all(not {GQA, MASK} & {r["key"] for r in s["rows"]} for s in form.form(get("anima"))["sections"])
    assert "krea2_native_gqa=1" not in _tokens({}, tmp_path)
    assert all(not token.startswith("background_kept=") for token in _tokens({}, tmp_path))
    selected = {GQA: True, MASK: "Half", "MASKED_TRAINING": True}
    assert "krea2_native_gqa=1" in _tokens(selected, tmp_path)
    assert "background_kept=0.5" in _tokens(selected, tmp_path)
    assert "background_kept=0.25" in _tokens({**selected, MASK: "Quarter"}, tmp_path)
    assert "background_kept=0.5" not in _tokens({**selected, "MASKED_TRAINING": False}, tmp_path)


@pytest.mark.parametrize("settings", [{"BATCH_SIZE": "Auto"}, {"NETWORK_TYPE": "LoKR"}])
def test_explicit_thinning_conflicts_rejected_at_start(settings, tmp_path):
    values = {"MASKED_TRAINING": True, MASK: "Half", **settings}
    assert launch.background_thinning_problem(K2, _inputs(values, tmp_path))
    assert not launch.background_thinning_problem(K2, _inputs({**values, MASK: "All"}, tmp_path))


@pytest.mark.parametrize("batch", ["1", "2", "4"])
@pytest.mark.parametrize(("method", "selective"),
                         [("Standard", False), ("Global replay", False), ("Global replay", True)])
def test_fixed_masked_batches_reach_start_in_standard_and_replay_modes(batch, method, selective, tmp_path):
    values = {"MASKED_TRAINING": True, MASK: "Half", "BATCH_SIZE": batch,
              "KREA2_TRAINING_METHOD": method, "KREA2_SELECTIVE_BLOCK_CHECK": selective}
    inputs = _inputs(values, tmp_path)
    assert not launch.background_thinning_problem(K2, inputs)
    tokens = _tokens(values, tmp_path)
    assert "background_kept=0.5" in tokens
    assert ("training_method=global_replay" in tokens) == (method == "Global replay")
    assert ("selective_block_check=1" in tokens) == selective
    assert launch.batch_size(K2, inputs) == int(batch)


def test_web_plan_uses_same_options_as_start(tmp_path):
    path = tmp_path / "RAW.safetensors"
    path.touch()
    values = {"MASKED_TRAINING": True, GQA: True, MASK: "Quarter", "image_folder": str(tmp_path)}
    key = next(f.pref_key for f in K2.model_files if f.role == "dit")
    run = batch_plan.run_for(K2, values, {key: str(path)})
    assert run["family_options"]["background_kept"] == "0.25"
    assert run["family_options"]["krea2_native_gqa"] == "1"


def test_fit_budget_accounts_for_both_options_and_separates_history():
    def plan(options):
        return vram_plan.shared_plan(K2, K2.load_driver(), "bf16", 8,
            run={"network_dim": 32, "family_options": options},
            megapixels=0.5, free_gb=23, card_gb=24, use_history=False)
    base = plan({})
    gqa = plan({"krea2_native_gqa": "1"})
    both = plan({"krea2_native_gqa": "1", "background_kept": "0.5"})
    assert gqa["extra_gb"] - base["extra_gb"] == pytest.approx(0.9)
    assert both["extra_gb"] - base["extra_gb"] == pytest.approx(1.9)
    assert dict(both["breakdown"])["Background thinning provisional reserve"] == 1
    assert vram_plan.recipe_key("krea2", "bf16", {}, None, megapixels=.5, pictures=1) != vram_plan.recipe_key(
        "krea2", "bf16", {"family_options": {"krea2_native_gqa": "1"}},
        None, megapixels=.5, pictures=1)

@pytest.mark.parametrize("blocker", [{"BATCH_SIZE": "Auto"}, {"NETWORK_TYPE": "LoKR"}])
def test_web_plan_reports_incompatible_selection_before_any_gpu_probe(blocker, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("rejected settings must not reach the planner")
    monkeypatch.setattr(batch_plan, "request", unexpected)
    values = {"MASKED_TRAINING": True, MASK: "Half", "KREA2_TRAINING_METHOD": "Global replay", **blocker}
    report, stale = batch_plan.preview(K2, values, {})
    assert not stale
    assert report["unavailable"] and "Background thinning" in report["reason"]
    assert "fixed batch size" in report["reason"]


def test_explicit_replay_compile_has_uncalibrated_peak_warning():
    def plan(mode):
        return vram_plan.shared_plan(K2, K2.load_driver(), "int8", 0,
            run={"network_dim": 32, "global_replay": True, "compile_blocks": mode},
            megapixels=0.5, free_gb=23, card_gb=24, use_history=False)
    ordinary, explicit = plan("auto"), plan("on")
    assert "compilation peak is not calibrated" not in ordinary["reason"]
    assert "compilation peak is not calibrated" in explicit["reason"]
    assert ordinary["total_gb"] == explicit["total_gb"]
