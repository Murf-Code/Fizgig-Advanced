"""Starting-rate Adaptive LR: old limits are ignored, the starting rate is validated, and UI/CLI agree."""
import os
import sys
import pytest
from fizgig.families import checks, form, launch, registry
from fizgig.training.adaptive_lr import AdaptiveLR

KEYS = ("ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX")

@pytest.mark.parametrize("key", ["moss_image", "krea2", "anima", "klein", "zimage", "flux3", "sdxl"])
def test_only_starting_rate_visible(key):
    desc = registry.get(key)
    rows = {r["key"]: r for s in form.form(desc)["sections"] for r in s["rows"] if r}
    assert not set(KEYS) & rows.keys()
    if desc.adaptive_lr:
        st = form.state(desc, {**form.DEFAULTS, "ADAPTIVE_LR": True, "OPTIMIZER_TYPE": "adamw",
                               "LEARNING_RATE": "0.00045", "ADAPTIVE_LR_MIN": "bad"})
        assert "LEARNING_RATE" not in st["disabled"]
        assert set(KEYS) <= set(st["hidden"])

@pytest.mark.parametrize("rate", [0.00045, .02, .005])
def test_emergency_bounds(rate):
    a = AdaptiveLR.from_start(rate)
    assert a.min_lr == pytest.approx(rate * 1e-6, rel=1e-12, abs=0)
    assert a.max_lr == pytest.approx(rate * 1e6)
    assert a.ceiling is None
    a.ceiling = rate * 2
    assert a._top() == rate * 2

@pytest.mark.parametrize("rate", ["", "bad", "nan", "inf", "0", "-1", "1e308", "1e-320"])
def test_bad_starting_rate(rate):
    v = {"ADAPTIVE_LR": True, "LEARNING_RATE": rate}
    assert checks.learning_rate(v)
    assert checks.learning_rate_range(v)
    with pytest.raises(ValueError):
        AdaptiveLR.from_start(rate)

def test_legacy_limits_ignored_and_not_saved():
    desc = registry.get("moss_image")
    v = {**form.DEFAULTS, "ADAPTIVE_LR": True, "LEARNING_RATE": "0.00045",
         "ADAPTIVE_LR_MIN": "bad", "ADAPTIVE_LR_MAX": "0"}
    assert not checks.learning_rate_range(v)
    assert not set(KEYS) & form.to_preset(desc, v).keys()
    assert float(form.apply_preset(desc, form.DEFAULTS, v)["LEARNING_RATE"]) == .00045
    st = form.state(desc, {**v, "LEARNING_RATE": "bad"})
    assert "positive finite" in st["notes"]["LEARNING_RATE"]

def test_trainer_gets_your_value(tmp_path):
    moss = registry.get("moss_image")
    img = tmp_path / "imgs"
    img.mkdir()
    (img / "a.png").write_bytes(b"x")
    (img / "a.txt").write_text("zwxem a photo", encoding="utf-8")
    models = {}
    for mf in moss.model_files:
        if mf.required or mf.pref_key == moss.training_adapter:
            f = tmp_path / f"{mf.pref_key}.safetensors"
            f.write_bytes(b"0")
            models[mf.pref_key] = str(f)
    inp = form.inputs(moss, {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
                             "DATASET_CONFIG": str(tmp_path / "dataset.toml"), "OPTIMIZER_TYPE": "adamw8bit",
                             "ADAPTIVE_LR": True, "LEARNING_RATE": "0.00045", "ADAPTIVE_LR_MIN": "bad", "ADAPTIVE_LR_MAX": "0"},
                      models=models, python=sys.executable, repo_dir=str(tmp_path), image_folder=str(img),
                      cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "out" / "sample"))
    plan = launch.plan(moss, inp)
    cmd = plan.stages[-1].cmd
    assert "--adaptive_lr" in cmd and "--adaptive_lr_min" not in cmd and "--adaptive_lr_max" not in cmd
    assert float(cmd[cmd.index("--learning_rate") + 1]) == pytest.approx(.00045)
    assert "ADAPTIVE_LR_MIN" not in inp and "ADAPTIVE_LR_MAX" not in inp
    assert not any("Adaptive" in p for p in plan.problems)
    src = open(os.path.join(os.path.dirname(form.__file__), "train.py"), encoding="utf-8").read()
    assert 'p.add_argument("--adaptive_lr_min", type=float' in src  # legacy CLI accepted
    assert "AdaptiveLR.from_start(learning_rate" in src

