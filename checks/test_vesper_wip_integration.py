"""Regression coverage for WIP integration, not a CUDA throughput qualification."""
import ast
from pathlib import Path

import pytest

from fizgig.training import vesper
from fizgig.families import form, launch
from fizgig.families.registry import get


def test_resume_accum_is_initialized_before_real_trainer_guard():
    # Inspect the actual trainer path: a component-only continuation test missed this.
    path = Path(__file__).resolve().parents[1] / "src/fizgig/families/train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_train_family")
    assign = [n.lineno for n in fn.body if isinstance(n, ast.Assign) and
              any(isinstance(t, ast.Name) and t.id == "accum" for t in n.targets)]
    guard = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and
                 isinstance(n.func, ast.Attribute) and n.func.attr == "require_resume_recipe")
    assert len(assign) == 1 and assign[0] < guard.lineno
    meta = {"epoch_order": {"order": 1}, "learning_rate": .005, "gradient_accumulation_steps": 1}
    vesper.require_resume_recipe(meta, order={"order": 1}, rate=.005, batch=1, accumulation=1)
    for change in ({"rate": .004}, {"batch": 2}, {"accumulation": 2}, {"order": {}}):
        with pytest.raises(RuntimeError, match="unchanged"):
            vesper.require_resume_recipe(meta, **({"order": {"order": 1}, "rate": .005,
                                                "batch": 1, "accumulation": 1} | change))


@pytest.mark.parametrize("changes, message", [
    ({"NETWORK_TYPE": "LoKR"}, "ordinary LoRA"),
    ({"LEARNING_RATE": "0"}, "Learning rate"),
    ({"LEARNING_RATE": "nan"}, "Learning rate"),
    ({"GRADIENT_ACCUMULATION": "1.5"}, "Gradient accumulation"),
    ({"FAMILY_EMA": "1.5"}, "EMA"),
    ({"LR_WARMUP_STEPS": "1"}, "constant LR schedule"),
])
def test_launch_refuses_incompatible_vesper(tmp_path, changes, message):
    desc = get("krea2")
    values = {**form.DEFAULTS, "OPTIMIZER_TYPE": "lora_tsd", "OPTIMIZER_ARGS": vesper.COMPACT_ARGS,
              "KREA2_TRAINING_METHOD": "Global replay", "KREA2_SELECTIVE_BLOCK_CHECK": True,
              "KREA2_SELECTIVE_COMPENSATION": False, "LEARNING_RATE": ".005",
              "FAMILY_EMA": "0.98 (recommended)", "GRADIENT_ACCUMULATION": "1",
              "ADAPTIVE_LR": False, "KREA2_PER_IMAGE_LR": False, "KREA2_WARMUP_LOOK": False,
              "KREA2_AUTO_RECAPTION": False, "VALIDATION_EARLY_STOP": False,
              "STAGE_MP": "Off", "LR_SCHEDULER": "constant", "LR_WARMUP_STEPS": "0"}
    def problems(v):
        inputs = form.inputs(desc, v, models={}, python="python", repo_dir=str(tmp_path),
                             image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
        return [e for e in launch.start_problems(desc, inputs) if e.startswith("Vesper-ME:")]
    assert problems(values) == []
    assert problems({**values, "VALIDATION_LOSS": True, "VALIDATION_EARLY_STOP": True}) == []
    for accum in ("2", "4"):
        assert problems({**values, "GRADIENT_ACCUMULATION": accum}) == []
    for decay in ("Off", "0.95", "0.99", form.EMA_SHORT):
        assert problems({**values, "FAMILY_EMA": decay}) == []
    assert any(message in e for e in problems({**values, **changes}))
    for lr in (".004", ".005", ".006", "0.00025"):
        assert problems({**values, "LEARNING_RATE": lr}) == []
        assert problems({**values, "LEARNING_RATE": lr, "ADAPTIVE_LR": True,
                         "LR_SCHEDULER": "cosine", "LR_WARMUP_STEPS": "10"}) == []



def zero_probe(prior=None):
    prior = [None]*28 if prior is None else prior
    blank = {"score": None, "reason": "zero", "observability": None}
    report = {"step": 8 if prior == [None]*28 else 16, "pairs": 224,
              "fallbacks": 224, "invalid_pairs": 0, "pair_mismatches": 0,
              "valid_reference_blocks": 0, "valid_candidate_blocks": 0,
              "mask_match": True, "reference_active": list(range(28)),
              "candidate_active": list(range(28)), "reference_ema": [None]*28,
              "candidate_ema": [None]*28, "reference_pair_seconds": 0.,
              "candidate_pair_seconds": 0., "max_term_relative_error": 0.,
              "blocks": {str(i): {"matched": True, "missing": False, "reference": dict(blank),
                                   "candidate": dict(blank)} for i in range(28)}}
    return {"same_state_fast_gate": True, "speed_shadow": report, "cosines": {},
            "same_state_prior_ema": prior, "same_state_decay": .5}


def test_no_score_probe_is_valid_runtime_but_not_research_qualification():
    for prior in ([None]*28, [.2]*28):
        probe = zero_probe(prior)
        step = probe["speed_shadow"]["step"]
        report = vesper.validate_fast_probe(probe, step, prior=prior, allow_unscored=True)
        assert report["candidate_active"] == list(range(28))
        with pytest.raises(RuntimeError, match="mismatch"):
            vesper.validate_fast_probe(probe, step, prior=prior)
        probe["speed_shadow"]["pair_mismatches"] = 1
        with pytest.raises(RuntimeError, match="mismatch"):
            vesper.validate_fast_probe(probe, step, prior=prior, allow_unscored=True)


def test_vesper_mid_epoch_save_stop_does_not_create_request(tmp_path):
    from fizgig.web import server
    result = server._save_stop(str(tmp_path), "Training", "krea2",
                               {"OPTIMIZER_TYPE": "lora_tsd", "OPTIMIZER_ARGS": vesper.COMPACT_ARGS}, False)
    assert "epoch boundary" in result["error"]
    assert not (tmp_path / ".savestop_now").exists()


def test_actual_dual_selector_zero_gradient_probe():
    import torch
    from fizgig.training.selective_effective_shadow import ProbeAudit
    from fizgig.training.selective_effective_score import block_score
    a = torch.tensor([[1., 0., 0., 0.], [0., 2., 0., 0.]])
    b = a.T.contiguous()
    args = (a, b, a * .9, b * .9, torch.zeros_like(a), torch.zeros_like(b), 1.)
    audit = ProbeAudit(8)
    for block in range(28):
        terms = [audit.pair(args) for _ in range(8)]
        audit.block(block, block_score([x[0] for x in terms]), [x[1] for x in terms])
    old = [None]*28
    report, _ = audit.finish(old, old, .5, sum(audit.seconds))
    assert report["pairs"] == 224 and report["valid_reference_blocks"] == 0
    assert not report["invalid_pairs"] and not report["pair_mismatches"]
    snapshot = {"same_state_fast_gate": True, "speed_shadow": report, "cosines": {},
                "same_state_prior_ema": old, "same_state_decay": .5}
    assert vesper.validate_fast_probe(snapshot, 8, prior=old, allow_unscored=True)["candidate_active"] == list(range(28))
    assert not vesper.shadow_gate([{"selective_probe": snapshot}], (8,))["passed"]


def test_vesper_adaptive_resume_requires_saved_mode_and_signal():
    recipe = dict(order={"order": 1}, rate=.004, batch=1, accumulation=1)
    meta = dict(epoch_order=recipe["order"], learning_rate=.004, gradient_accumulation_steps=1)
    vesper.require_resume_recipe(meta, **recipe)
    with pytest.raises(RuntimeError, match="original Adaptive LR mode"):
        vesper.require_resume_recipe(meta, **recipe, adaptive=True)
    meta.update(adaptive_lr_state={"best_loss": .25}, vesper_adaptive_lr_on_val=True)
    vesper.require_resume_recipe(meta, **recipe, adaptive=True)
    with pytest.raises(RuntimeError, match="original Adaptive LR mode"):
        vesper.require_resume_recipe(meta, **recipe)
    with pytest.raises(RuntimeError, match="original loss signal"):
        vesper.require_resume_recipe(meta, **recipe, adaptive=True, adaptive_on_val=False)
    with pytest.raises(RuntimeError, match="original loss signal"):
        vesper.require_resume_recipe({**meta, "adaptive_lr_state": {}}, **recipe, adaptive=True)


def test_vesper_form_preserves_start_rate_and_adaptive_choice():
    vals = {**form.DEFAULTS, "OPTIMIZER_TYPE": "lora_tsd", "OPTIMIZER_ARGS": vesper.COMPACT_ARGS,
            "LEARNING_RATE": ".004", "ADAPTIVE_LR": True}
    state = form.state(get("krea2"), vals)
    assert "LEARNING_RATE" not in state["force"]
    assert "ADAPTIVE_LR" not in state["force"]
    assert "ADAPTIVE_LR" not in state["disabled"]
    assert "suggested" in state["notes"]["LEARNING_RATE"]


def test_vesper_independent_of_training_method():
    from fizgig.families.registry import training_families
    recipe = dict(args=vesper.COMPACT_ARGS, compensation=False, finetune=False,
                  accumulation=1, rate=.005, ema=.98, adaptive=False, per_image=False,
                  recaption=False, early_stop=False, staged=False)
    for desc in training_families():
        assert "lora" in desc.network_types
        assert not vesper.recipe_problems(selective=False, **recipe), desc.key
    assert not vesper.recipe_problems(selective=True, **recipe)
    assert vesper.recipe_problems(selective=False, plain_lora=False, **recipe)


def test_vesper_resume_separates_selector_from_optimizer_counter():
    old = {"version":1,"step":8,"counter":8,"selector":{"meta":{"optimizer_steps":8}}}
    assert vesper.continuation_counter(old, method="selective_global_replay", step=8, scales=[1.]) == 8
    with pytest.raises(RuntimeError, match="method differs"):
        vesper.continuation_counter(old, method="standard", step=8, scales=[1.])
    skipped = {**old, "counter":7, "selector":{"meta":{"optimizer_steps":7}}}
    assert vesper.continuation_counter(skipped, method="selective_global_replay", step=8, scales=[1.]) == 7
    with pytest.raises(RuntimeError, match="update counters disagree"):
        vesper.continuation_counter({**skipped, "selector":old["selector"]}, method="selective_global_replay", step=8, scales=[1.])
    standard = {"version":1,"step":8,"counter":7,"selector":None,"training_method":"standard","scales":[1.]}
    assert vesper.continuation_counter(standard, method="standard", step=8, scales=[1.]) == 7
    with pytest.raises(RuntimeError, match="method differs"):
        vesper.continuation_counter(standard, method="global_replay", step=8, scales=[1.])
    with pytest.raises(RuntimeError, match="scales differ"):
        vesper.continuation_counter(standard, method="standard", step=8, scales=[2.])


@pytest.mark.parametrize("family", ("krea2", "anima", "moss_image"))
def test_vesper_preserves_image_weighting_and_recaption(family, tmp_path):
    desc = get(family)
    v = {**form.DEFAULTS, "LORA_NAME": "test", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
         "DATASET_CONFIG": str(tmp_path / "dataset.toml"),
         "OPTIMIZER_TYPE": "lora_tsd", "OPTIMIZER_ARGS": vesper.COMPACT_ARGS,
         "LEARNING_RATE": ".005", "FAMILY_EMA": "0.98 (recommended)",
         "GRADIENT_ACCUMULATION": "1", "STAGE_MP": "Off", "LR_SCHEDULER": "constant",
         "LR_WARMUP_STEPS": "0", "VALIDATION_EARLY_STOP": False, "KREA2_SELECTIVE_COMPENSATION": False,
         "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True,
         "KREA2_WARMUP_LOOK": True, "KREA2_AUTO_RECAPTION": True}
    s = form.state(desc, v, captioner="available")
    for key in ("KREA2_LOSS_WATCH", "KREA2_PER_IMAGE_LR", "KREA2_WARMUP_LOOK", "KREA2_AUTO_RECAPTION"):
        assert key not in s["disabled"] + s["hidden"], key
        assert s["force"].get(key, True), key
    inp = form.inputs(desc, v, models={}, python="python", repo_dir=str(tmp_path),
                      image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path),
                      captioner="available")
    assert not [e for e in launch.start_problems(desc, inp) if e.startswith("Vesper-ME:")]
    cmd = launch.train_command(desc, inp, launch.LaunchPlan())
    assert {"--log_per_image_loss", "--per_image_lr", "--warmup_look_outliers", "--auto_recaption"} <= set(cmd)



@pytest.mark.parametrize("value", ["0.5", "1", "2.5", "3", "4", "6"])
def test_vesper_accepts_adjustable_magnitude(value):
    recipe = dict(args=vesper.COMPACT_ARGS.replace("magnitude_scale=3", "magnitude_scale="+value),
                  compensation=False, finetune=False, accumulation=1, rate=.005, ema=.98,
                  adaptive=False, per_image=False, recaption=False, early_stop=False, staged=False)
    assert not vesper.recipe_problems(selective=False, **recipe)
    assert not vesper.recipe_problems(selective=True, **recipe)
    assert vesper.resume_magnitude({"magnitude_scale": float(value)}, float(value)) == float(value)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "True"])
def test_vesper_invalid_magnitude(value):
    recipe = dict(args=vesper.COMPACT_ARGS.replace("magnitude_scale=3", "magnitude_scale="+value),
                  compensation=False, finetune=False, accumulation=1, rate=.005, ema=.98,
                  adaptive=False, per_image=False, recaption=False, early_stop=False, staged=False)
    assert any("Magnitude" in s for s in vesper.recipe_problems(selective=False, **recipe))


def test_vesper_magnitude_continuation_preserves_legacy_default():
    assert vesper.resume_magnitude({}, 3) == 3
    with pytest.raises(RuntimeError, match="original magnitude"):
        vesper.resume_magnitude({}, 2)
    with pytest.raises(RuntimeError, match="original magnitude"):
        vesper.resume_magnitude({"magnitude_scale": 2.5}, 3)
