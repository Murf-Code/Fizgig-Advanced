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
