"""Exercise the form, launch plan, and constructor without allocating GPU state."""
import builtins
import importlib

import pytest
import torch

from fizgig.families import form, ft, launch
from fizgig.families.registry import get
from fizgig.training.optimizer_metadata import OptimizerConfigError
from fizgig.training.optimizers import create_optimizer


@pytest.fixture
def inputs(tmp_path):
    desc = get("krea2")

    def build(name, args="", **other):
        values = {**form.DEFAULTS, "OPTIMIZER_TYPE": name, "OPTIMIZER_ARGS": args,
                  "NETWORK_DIM": "32", "NETWORK_ALPHA": "32", "LEARNING_RATE": ".001",
                  "FAMILY_PRECISION": "Native INT8", "DATASET_CONFIG": str(tmp_path / "dataset.toml"),
                  "LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "preflight", "SAMPLE_ENABLED": False,
                  **other}
        return values, form.inputs(desc, values, models={}, python="python", repo_dir=str(tmp_path),
                                   image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
    return desc, build


def test_custom_optimizer_survives_preset_form_and_construction(inputs, monkeypatch):
    desc, build = inputs
    raw = "momentum=0.9 nesterov=True"
    values, st = build("torch.optim.SGD", raw)
    restored = form.apply_preset(desc, form.DEFAULTS, values, whole=True)
    assert restored["OPTIMIZER_TYPE"] == "torch.optim.SGD"
    assert restored["OPTIMIZER_ARGS"] == raw
    assert form.state(desc, values)["force"].get("OPTIMIZER_ARGS", raw) == raw
    original_import = importlib.import_module

    def imported(name, *args, **kwargs):
        assert name != "torch.optim", "lightweight preflight imported a custom class"
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(importlib, "import_module", imported)
        assert not any(p.startswith(("Unknown optimizer", "Unsupported Optimizer Args", "Optimizer Args:"))
                       for p in launch.start_problems(desc, st))
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--optimizer_type") + 1] == "torch.optim.SGD"
    assert cmd[cmd.index("--optimizer_args") + 1] == raw
    p = torch.nn.Parameter(torch.ones(4, 4))
    opt, label = create_optimizer("torch.optim.SGD", [p], .02, raw)
    assert isinstance(opt, torch.optim.SGD) and label.endswith(f"({raw})")
    assert opt.param_groups[0]["momentum"] == .9 and opt.param_groups[0]["nesterov"]
    p.grad = torch.ones_like(p)
    opt.step()
    torch.testing.assert_close(p, torch.full_like(p, 1 - .02 * 1.9))


@pytest.mark.parametrize(
    ("name", "args", "diagnostic"),
    [("missing_optimizer", "", "Unknown optimizer"),
     ("adamw", "misspelled_kwarg=1", "Unsupported Optimizer Args"),
     ("adamw8bit", "misspelled_kwarg=1", "Unsupported Optimizer Args"),
     ("adafactor", "unfinished", "key=value")],
)
def test_invalid_optimizer_is_visible_before_building_launch_stages(inputs, name, args, diagnostic):
    desc, build = inputs
    values, st = build(name, args)
    assert diagnostic in form.state(desc, values)["notes"]["OPTIMIZER_ARGS"]
    p = launch.plan(desc, st)
    assert any(diagnostic in issue for issue in p.problems)
    assert not p.stages


def test_fine_tune_stops_instead_of_substituting_and_uses_explicit_choice(inputs, monkeypatch):
    p = torch.nn.Parameter(torch.ones(4, 4))
    real_import = builtins.__import__

    def import_without_adafactor(name, *a, **kw):
        if name == "transformers.optimization":
            raise ImportError("fixture missing Transformers")
        return real_import(name, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", import_without_adafactor)
        with pytest.raises(ValueError, match="fine-tune optimizer adafactor"):
            ft.make_optimizer([p], .001, "adafactor")
    with pytest.raises(OptimizerConfigError, match="supported full fine-tune optimizer"):
        ft.make_optimizer([p], .001, "unrecognized")

    desc, build = inputs
    kind = dict(form.kinds(desc))["finetune"]
    values, bad = build("adamw", FAMILY_KIND=kind, FAMILY_FT_OPTIMIZER="unrecognized")
    assert "supported full fine-tune optimizer" in form.state(desc, values)["notes"]["FAMILY_FT_OPTIMIZER"]
    assert any("supported full fine-tune optimizer" in issue for issue in launch.start_problems(desc, bad))
    _, st = build("adamw", FAMILY_KIND=kind, FAMILY_FT_OPTIMIZER="Adafactor (recommended)")
    cmd = launch.train_command(desc, st, launch.LaunchPlan())
    assert cmd[cmd.index("--ft_optimizer") + 1] == "adafactor"
    opt, label = ft.make_optimizer([p], .001, "adamw")
    assert isinstance(opt, torch.optim.AdamW) and label == "adamw"


@pytest.mark.parametrize("args,problem", [("eps=", "complete key=value"), ("=1", "complete key=value"),
                                          ("eps=1e-8 eps=1e-6", "duplicate optimizer arg")])
def test_malformed_and_duplicate_args_stop_launch(inputs, args, problem):
    desc, build = inputs
    values, st = build("adamw", args)
    assert problem in form.state(desc, values)["notes"]["OPTIMIZER_ARGS"]
    plan = launch.plan(desc, st)
    assert any(problem in issue for issue in plan.problems)
    assert not plan.stages


def test_preset_optimizer_change_does_not_inherit_previous_args(inputs):
    desc, build = inputs
    values, _ = build("adamw8bit", "betas=0.9,0.99 min_8bit_size=4096")
    changed = form.apply_preset(desc, values, {"OPTIMIZER_TYPE": "came"})
    assert changed["OPTIMIZER_ARGS"] == ""
    explicit = form.apply_preset(desc, values, {"OPTIMIZER_TYPE": "came", "OPTIMIZER_ARGS": "weight_decay=0.03"})
    assert explicit["OPTIMIZER_ARGS"] == "weight_decay=0.03"
    restored = form.apply_preset(desc, form.DEFAULTS, values, whole=True)
    assert restored["OPTIMIZER_ARGS"] == values["OPTIMIZER_ARGS"]
    values["__opt_args"] = {"came": "weight_decay=0.03"}
    assert "__opt_args" not in form.to_preset(desc, values)
    assert "__opt_args" not in form.inputs(desc, values, models={}, python="python", repo_dir=".",
                                             image_folder="", cache_root="", samples_dir="")


@pytest.mark.parametrize("raw,problem", [
    ("momentum=", "complete key=value"),
    ("magnitude_scale=2 magnitude_scale=3", "duplicate optimizer arg"),
    ("d_coef=1 d_coef=2", "duplicate optimizer arg"),
])
def test_legacy_stripping_cannot_hide_invalid_arguments(inputs, raw, problem):
    from fizgig.training.optimizer_metadata import builtin_optimizer_args, lora_optimizer_problem
    desc, build = inputs
    assert builtin_optimizer_args("adamw", raw) == raw
    assert problem in lora_optimizer_problem("adamw", raw)
    values, st = build("adamw", raw)
    assert problem in form.state(desc, values)["notes"]["OPTIMIZER_ARGS"]
    plan = launch.plan(desc, st)
    assert any(problem in issue for issue in plan.problems)
    assert not plan.stages
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    with pytest.raises(ValueError, match=problem):
        create_optimizer("adamw", [parameter], .001, raw)


def test_schedule_free_preset_switch_restores_settings_unless_preset_overrides():
    from fizgig.families import form
    from fizgig.families.registry import get

    desc = get("krea2")
    original = {**form.DEFAULTS, "OPTIMIZER_TYPE": "adamw", "LEARNING_RATE": "0.00042",
                "FAMILY_EMA": "0.99", "FAMILY_EMA_CPU": True, "MAX_GRAD_NORM": "1.5", "ADAPTIVE_LR": True}
    entering = form.apply_preset(desc, original, {"OPTIMIZER_TYPE": "prodigyplus"})
    active = {**entering, **form.state(desc, entering)["force"]}
    assert active["FAMILY_EMA"] == "Off"
    assert active["MAX_GRAD_NORM"] == "0"
    assert "__prodigyplus_previous" not in form.to_preset(desc, active)
    leaving = form.apply_preset(desc, active, {"OPTIMIZER_TYPE": "adamw", "MAX_GRAD_NORM": "2"})
    assert "__prodigyplus_previous" not in leaving
    for key in ("LEARNING_RATE", "FAMILY_EMA", "FAMILY_EMA_CPU", "ADAPTIVE_LR"):
        assert leaving[key] == original[key], key
    assert leaving["MAX_GRAD_NORM"] == "2"
