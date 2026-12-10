"""CAME is a vendored, opt-in, fixed-rate LoRA optimizer (#416)."""
import copy
import io
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families import form, launch, registry, vram_plan
from fizgig.training.came import CAME
from fizgig.training.optimizer_metadata import lora_optimizer_problem
from fizgig.training.optimizers import (
    MUON_DEFAULT_ARGS, available_optimizers, create_optimizer, optimizer_lr, owns_its_rate,
)


def test_opt_in_form_and_launch_keep_explicit_rate(tmp_path):
    assert "came" in available_optimizers(probe=False)
    desc = registry.get("moss_image")
    values = {**form.DEFAULTS, "OPTIMIZER_TYPE": "came", "OPTIMIZER_ARGS": "weight_decay=.02",
              "LEARNING_RATE": "0.00005", "LORA_OUTPUT_DIR": str(tmp_path), "LORA_NAME": "came",
              "ADAPTIVE_LR": True, "DATASET_CONFIG": str(tmp_path / "dataset.toml")}
    rows = {r["key"]: r for s in form.form(desc)["sections"] for r in s["rows"] if r}
    assert "came" in rows["OPTIMIZER_TYPE"]["choices"]
    assert rows["OPTIMIZER_TYPE"]["choice_labels"]["came"] == "CAME"
    assert form.DEFAULTS["OPTIMIZER_TYPE"] != "came"
    st = form.state(desc, values)
    assert "LEARNING_RATE" not in st["disabled"] and "ADAPTIVE_LR" not in st["disabled"]
    inputs = form.inputs(desc, values, models={}, python="python", repo_dir=str(tmp_path),
                         image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
    cmd = launch.train_command(desc, inputs, launch.LaunchPlan())
    assert cmd[cmd.index("--optimizer_type") + 1] == "came"
    assert float(cmd[cmd.index("--learning_rate") + 1]) == 5e-5
    assert "--adaptive_lr" in cmd
    cmd = launch.train_command(desc, {**inputs, "ADAPTIVE_LR": False, "LR_SCHEDULER": "linear"}, launch.LaunchPlan())
    assert cmd[cmd.index("--lr_scheduler") + 1] == "linear"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deterministic_checkpoint_continuation_and_memory(dtype):
    gen = torch.Generator().manual_seed(416)
    shapes = ((5, 17), (9,))
    pulses = [
        [torch.randn(shape, generator=gen).to(dtype) if i else torch.zeros(shape, dtype=dtype) for shape in shapes]
        for i in range(9)
    ]
    params = [nn.Parameter(torch.zeros(shape, dtype=dtype)) for shape in shapes]
    opt, label = create_optimizer("came", params, 5e-5, "weight_decay=.01")
    assert isinstance(opt, CAME) and label == "came(weight_decay=.01)"
    assert not owns_its_rate(opt) and optimizer_lr(opt) == 5e-5

    def step(optimizer, parameters, pulse):
        for p, g in zip(parameters, pulse):
            p.grad = g.clone()
        optimizer.step()
        for p in parameters:
            assert p.dtype == dtype and torch.isfinite(p).all()
            for v in optimizer.state[p].values():
                if torch.is_tensor(v):
                    assert v.dtype == torch.float32 and torch.isfinite(v).all()

    for pulse in pulses[:4]:
        step(opt, params, pulse)
    path = io.BytesIO()
    torch.save(opt.state_dict(), path)
    path.seek(0)
    sd = torch.load(path, weights_only=True)
    resumed = [nn.Parameter(p.detach().clone()) for p in params]
    other, _ = create_optimizer("came", resumed, 1e-4)
    other.load_state_dict(sd)
    assert optimizer_lr(other) == 5e-5
    for pulse in pulses[4:]:
        step(opt, params, pulse)
        step(other, resumed, pulse)
        for p, q in zip(params, resumed):
            assert torch.equal(p, q)
            for key, v in opt.state[p].items():
                w = other.state[q][key]
                if torch.is_tensor(v):
                    assert torch.equal(v, w)
                else:
                    assert v == w
    assert all(torch.count_nonzero(p) > 0 for p in params)
    realized = sum(t.numel() * t.element_size() for t in opt.state[params[0]].values() if torch.is_tensor(t))
    a, b = shapes[0]
    assert realized == vram_plan._state_inventory([shapes[0]], "came", {}, factor_itemsize=params[0].element_size())
    components = vram_plan.optimizer_components(SimpleNamespace(trainable_dtype="bf16" if dtype == torch.bfloat16 else "fp32"),
                                                   [(17, 9)], a, "came", exact=True)
    assert not components["generic_optimizer"] and components["workspace_gib"] > 0
    assert components["state_gib"] * 2**30 == 4*a*(17+9) + 8*(17+9+2*a) + 8

    broken = copy.deepcopy(sd)
    first = broken["param_groups"][0]["params"][0]
    broken["state"][first]["exp_avg_res_row"] = torch.ones(1)
    with pytest.raises(ValueError, match="exp_avg_res_row"):
        other.load_state_dict(broken)


def test_ordinary_lr_control_and_legacy_args():
    p = nn.Parameter(torch.zeros(8, 9))
    opt, label = create_optimizer("came", [p], 5e-5, MUON_DEFAULT_ARGS)
    assert label == "came"
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.0)
    p.grad = torch.ones_like(p)
    opt.step()
    scheduler.step()
    copy_after_update = p.detach().clone()
    assert torch.count_nonzero(p) > 0 and optimizer_lr(opt) == 0
    opt.step()
    assert torch.equal(p, copy_after_update)


@pytest.mark.parametrize(("args", "diagnostic"), [
    ("relative_step=True", "relative_step"), ("no_such_option=1", "no_such_option"),
    ("eps=0,1e-16", "epsilon"), ("eps=1e-80,1e-16", "too small"), ("betas=0.9,0.999", "betas"),
    ("betas=0.9,1.0,0.999", "beta"), ("clip_threshold=0", "clip threshold"),
])
def test_invalid_args_preflight_and_build_without_fallback(args, diagnostic):
    assert diagnostic in lora_optimizer_problem("came", args)
    p = nn.Parameter(torch.zeros(4, 4))
    with pytest.raises(ValueError, match=diagnostic):
        create_optimizer("came", [p], 5e-5, args)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_confidence_weighting_cannot_amplify_final_update(dtype):
    # Constant sparse gradients / zero initialized factors create tiny
    # residual estimates. The final confidence-adjusted RMS must be bounded,
    # not only the intermediate Adafactor direction.
    p = nn.Parameter(torch.zeros(32, 1536, dtype=dtype))
    opt = CAME([p], lr=.0004, clip_threshold=1.)
    for i in range(24):
        grad = torch.zeros_like(p)
        grad[:, :16] = 1e-5 if i % 8 < 4 else -1e-5
        p.grad = grad
        before = p.detach().float().clone()
        opt.step()
        assert torch.isfinite(p).all()
        rms = (p.detach().float()-before).square().mean().sqrt()
        assert rms <= .00042  # allow BF16 store rounding
