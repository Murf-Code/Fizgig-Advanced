"""Focused integration regressions for opt-in Matrix optimizer choices."""
import io

import pytest
import torch

from fizgig.training.optimizer_me import create_me_optimizer, bounded_payload
from fizgig.training.optimizers import available_optimizers, create_optimizer
from fizgig.families import vram_plan


def test_adamw_me_native_parity_and_serialized_resume():
    torch.manual_seed(11)
    a = [torch.nn.Parameter(torch.randn(8, 12)) for _ in range(3)]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    me, _ = create_optimizer("adamw_me", a, .00025, "weight_decay=0.01")
    ref = torch.optim.AdamW(b, lr=.00025, weight_decay=.01, fused=False, foreach=True)
    for i in range(4):
        for j, (p, q) in enumerate(zip(a, b)):
            p.grad = None if i == 2 and j == 0 else torch.randn_like(p)
            q.grad = None if p.grad is None else p.grad.clone()
        me.step()
        ref.step()
        assert all(torch.equal(p, q) for p, q in zip(a, b))
    c = [torch.nn.Parameter(p.detach().clone()) for p in a]
    resumed = create_me_optimizer("adamw_me", c, .00025, {})
    f = io.BytesIO()
    torch.save(me.state_dict(), f)
    f.seek(0)
    resumed.load_state_dict(torch.load(f, weights_only=True))
    for p, q in zip(a, c):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
    me.step()
    resumed.step()
    assert all(torch.equal(p, q) for p, q in zip(a, c))
    assert me._fizgig_me_recipe == resumed._fizgig_me_recipe
    assert "adamw_me" in available_optimizers(probe=False)


def test_adamw_me_real_group_boundary():
    a = [torch.nn.Parameter(torch.empty(4096, 1088)) for _ in range(2)]
    opt = create_me_optimizer("adamw_me", a, .00025, {})
    assert len(opt.param_groups) == 2
    assert all(g["foreach"] is True and g["fused"] is False for g in opt.param_groups)


def test_memory_inventory():
    shapes = [(16384, 16384)] * 64
    rank = 64
    assert bounded_payload([10, 20], 32) == 120
    assert vram_plan.adapter_gb(shapes, rank, "adamw8bit_me") == vram_plan.adapter_gb(shapes, rank, "adamw8bit")
    assert vram_plan.step_gb(shapes, rank, "adamw8bit_me") == vram_plan.step_gb(shapes, rank, "adamw8bit")
    assert vram_plan.step_gb(shapes, rank, "adamw_me") == 64 / 1024
    assert vram_plan.step_gb(shapes, rank, "ademamix_me") == 64 / 1024
    assert vram_plan.step_gb(shapes, rank, "lion_me") == 0
    assert vram_plan.adapter_gb(shapes, rank, "ademamix_me") > vram_plan.adapter_gb(shapes, rank, "lion_me")


def test_incompatible_bounded_args_fail_closed():
    p = torch.nn.Parameter(torch.ones(4, 4))
    with pytest.raises(ValueError):
        create_optimizer("adamw_me", [p], .00025, "fused=True")


def test_native_adamw8bit_alias_shares_memory_history():
    assert vram_plan.key("krea2", "int8", "lora", "adamw8bit_me") == vram_plan.key("krea2", "int8", "lora", "adamw8bit")


def test_native_adamw8bit_alias_is_legacy_only(monkeypatch):
    from fizgig.training import optimizers
    from fizgig.families import form
    monkeypatch.setattr(optimizers.importlib.util, "find_spec", lambda name: object())
    names = available_optimizers(probe=False)
    assert "adamw8bit" in names
    assert "adamw8bit_me" not in names
    assert "adamw8bit_me" not in form._optimizers()
    assert optimizers.describe("adamw8bit_me") == optimizers.describe("adamw8bit")
    calls = []
    def fake_bnb(name):
        calls.append(name)
        return lambda params, **kwargs: torch.optim.AdamW(params, **kwargs)
    monkeypatch.setattr(optimizers, "_bnb", fake_bnb)
    p = torch.nn.Parameter(torch.ones(4, 4))
    create_optimizer("adamw8bit_me", [p], .00025)
    assert calls == ["AdamW8bit"]
