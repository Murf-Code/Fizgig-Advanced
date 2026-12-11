"""Vendored Prodigy + Schedule-Free and lossless export transaction."""
import copy

import pytest
import torch

from fizgig.training.prodigy_plus import ProdigyPlusScheduleFree
from fizgig.training.eval_weights import ScheduleFreeWeights, schedule_free
from fizgig.training.epoch_safety import StateRestorationError


def make(params):
    return ProdigyPlusScheduleFree(params, lr=1.0, d0=1e-5,
                                  weight_decay=.01, use_orthograd=True, eps=None,
                                  stochastic_rounding=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_schedulefree_export_preserves_exact_training_trajectory(dtype):
    g = torch.Generator().manual_seed(7)
    p = torch.nn.Parameter(torch.randn(48, 40, generator=g).to(dtype))
    q = torch.nn.Parameter(p.detach().clone())
    opt, control = make([p]), make([q])
    ev = ScheduleFreeWeights(opt)
    assert schedule_free(opt)
    # Export before the first step must not create empty optimizer state.
    ev.swap_in()
    ev.swap_out()
    assert not opt.state
    for i in range(20):
        grad = torch.randn(p.shape, generator=g).to(dtype)
        p.grad, q.grad = grad.clone(), grad.clone()
        opt.step()
        control.step()
        assert torch.equal(p, q)
        raw = p.detach().clone()
        state = copy.deepcopy(opt.state_dict())
        ev.swap_in()
        z = opt.state[p]["z"]
        beta = opt.param_groups[0]["betas"][0]
        expected = raw.lerp(z, 1 - 1 / beta)
        assert torch.equal(p, expected)
        with pytest.raises(StateRestorationError):
            ev.swap_in()
        ev.swap_out()
        ev.assert_raw()
        assert torch.equal(p, raw)
        assert opt.param_groups[0]["train_mode"]
        for key, value in state["state"][0].items():
            if torch.is_tensor(value):
                assert torch.equal(opt.state[p][key], value)
    assert torch.isfinite(p).all()


def test_schedulefree_partial_eval_failure_restores_training_weights(monkeypatch):
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt = make([p])
    p.grad = torch.ones_like(p)
    opt.step()
    ev = ScheduleFreeWeights(opt)
    raw = p.detach().clone()
    def broken():
        with torch.no_grad():
            p.add_(123)
        opt.param_groups[0]["train_mode"] = False
        raise RuntimeError("injected eval failure")
    monkeypatch.setattr(opt, "eval", broken)
    with pytest.raises(RuntimeError, match="injected eval"):
        ev.swap_in()
    ev.assert_raw()
    assert torch.equal(p, raw)


def test_optimizer_selection_and_form_preflight():
    from fizgig.training.optimizers import create_optimizer, available_optimizers, owns_its_rate
    from fizgig.training.optimizer_metadata import lora_optimizer_problem, PRODIGY_PLUS_DEFAULT_ARGS
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt, _ = create_optimizer("prodigyplus", [p], .0001)
    assert isinstance(opt, ProdigyPlusScheduleFree)
    assert "prodigyplus" in available_optimizers(probe=False) and owns_its_rate(opt)
    assert opt.param_groups[0]["lr"] == 1.0
    assert opt.param_groups[0]["d0"] == 1e-5
    for raw in ("use_schedulefree=False", "fused_back_pass=True", "betas=0,0.99"):
        assert lora_optimizer_problem("prodigyplus", raw)
        with pytest.raises(ValueError):
            create_optimizer("prodigyplus", [p], 1.0, raw)
    values = {**form.DEFAULTS, "OPTIMIZER_TYPE": "prodigyplus", "ADAPTIVE_LR": True,
              "LEARNING_RATE": ".0001", "FAMILY_EMA": "0.98 (recommended)"}
    state = form.state(get("krea2"), values)
    assert state["force"]["LEARNING_RATE"] == "1.0"
    assert state["force"]["FAMILY_EMA"] == "Off"
    assert state["force"]["OPTIMIZER_ARGS"] == PRODIGY_PLUS_DEFAULT_ARGS
    assert state["force"]["MAX_GRAD_NORM"] == "0"
    assert launch.prodigy(values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_resume_preserves_mixed_precision_optimizer_state(dtype):
    import io

    g = torch.Generator().manual_seed(70)
    p = torch.nn.Parameter((torch.randn(48, 40, generator=g) * .05).to(dtype))
    opt = ProdigyPlusScheduleFree([p], d0=1e-3, stochastic_rounding=False)
    for _ in range(20):
        p.grad = (torch.randn(p.shape, generator=g) + .25).to(dtype)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = ProdigyPlusScheduleFree([q], d0=1e-3, stochastic_rounding=False)
    snapshot = io.BytesIO()
    torch.save(opt.state_dict(), snapshot)
    snapshot.seek(0)
    resumed.load_state_dict(torch.load(snapshot, map_location="cpu", weights_only=True))
    for key, value in opt.state[p].items():
        if torch.is_tensor(value):
            assert resumed.state[q][key].dtype == value.dtype
            assert torch.equal(resumed.state[q][key], value)
    for _ in range(20):
        grad = (torch.randn(p.shape, generator=g) + .25).to(dtype)
        p.grad, q.grad = grad.clone(), grad.clone()
        opt.step()
        resumed.step()
        assert torch.equal(p, q)


def test_resume_rejects_eval_weights():
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt = make([p])
    p.grad = torch.ones_like(p)
    opt.step()
    with ScheduleFreeWeights(opt).averaged():
        with pytest.raises(ValueError, match="raw train-mode"):
            make([p]).load_state_dict(copy.deepcopy(opt.state_dict()))
