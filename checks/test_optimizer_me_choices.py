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

@pytest.mark.parametrize("amsgrad", [False, True])
def test_adamw_me_bf16_fp32_state_and_resume(amsgrad):
    torch.manual_seed(71)
    a = [torch.nn.Parameter(torch.randn(5, 9).bfloat16()) for _ in range(3)]
    b = [torch.nn.Parameter(p.detach().float()) for p in a]
    opt = create_me_optimizer("adamw_me", a, .01, {"amsgrad": amsgrad})
    ref = torch.optim.AdamW(b, lr=.01, amsgrad=amsgrad, foreach=True, fused=False)
    for step in range(7):
        for j, (p, q) in enumerate(zip(a, b)):
            q.data.copy_(p)
            p.grad = None if step == 2 and j == 0 else torch.randn_like(p)
            q.grad = None if p.grad is None else p.grad.float()
        opt.step()
        ref.step()
        for p, q in zip(a, b):
            assert torch.equal(p, q.bfloat16())
            for k, v in ref.state[q].items():
                assert torch.equal(opt.state[p][k], v)
        if step == 3:
            c = [torch.nn.Parameter(p.detach().clone()) for p in a]
            resumed = create_me_optimizer("adamw_me", c, .01, {"amsgrad": amsgrad})
            stream = io.BytesIO()
            torch.save(opt.state_dict(), stream)
            stream.seek(0)
            resumed.load_state_dict(torch.load(stream, weights_only=True))
            a, opt = c, resumed


@pytest.mark.parametrize("family", ["lion", "ademamix"])
def test_bounded_bf16_packed_storage_and_fp32_kernel_contract(family, monkeypatch):
    # CPU structural check only; real bitsandbytes CUDA qualification is separate.
    import importlib.util
    import sys
    import types
    from pathlib import Path
    def fake_kernel(name, grad, param, s1, beta1, eps, age, lr, **kwargs):
        assert grad.dtype == param.dtype == s1.dtype == torch.float32
        assert kwargs["state2"] is None or kwargs["state2"].dtype == torch.float32
        m = s1 if name == "lion" else s1[0]
        m.lerp_(grad, 1-beta1)
        if name == "ademamix":
            s1[1].lerp_(grad, 1-kwargs["beta3"])
            kwargs["state2"].lerp_(grad.square(), 1-kwargs["beta2"])
        param.mul_(1-lr*kwargs["weight_decay"]).add_(m.sign(), alpha=-lr)
    fake = types.SimpleNamespace(functional=types.SimpleNamespace(optimizer_update_32bit=fake_kernel))
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake)
    path = Path(__file__).resolve().parents[1] / "src/fizgig/training/adam_bounded_optimizer.py"
    spec = importlib.util.spec_from_file_location("_bounded_bf16_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(17)
    a = [torch.nn.Parameter(torch.randn(4, 7).bfloat16()) for _ in range(3)]
    b = [torch.nn.Parameter(p.detach().float()) for p in a]
    opt = module.BoundedOptimizer(a, family, lr=.01)
    ref = module.BoundedOptimizer(b, family, lr=.01)
    for step in range(6):
        pointers = [p.data_ptr() for p in a]
        for j, (p, q) in enumerate(zip(a, b)):
            q.data.copy_(p)
            p.grad = None if step == 2 and j == 1 else torch.randn_like(p)
            q.grad = None if p.grad is None else p.grad.float()
        opt.step()
        ref.step()
        assert pointers == [p.data_ptr() for p in a]
        for p, q in zip(a, b):
            assert torch.equal(p, q.bfloat16())
            for k, v in ref.state[q].items():
                if torch.is_tensor(v):
                    assert opt.state[p][k].dtype == torch.float32
                    assert torch.equal(opt.state[p][k], v)
                else:
                    assert opt.state[p][k] == v
        if step == 3:
            c = [torch.nn.Parameter(p.detach().clone()) for p in a]
            resumed = module.BoundedOptimizer(c, family, lr=.01)
            stream = io.BytesIO()
            torch.save(opt.state_dict(), stream)
            stream.seek(0)
            resumed.load_state_dict(torch.load(stream, weights_only=True))
            a, opt = c, resumed

def test_bf16_me_inventory_and_preview_guard():
    from types import SimpleNamespace
    from fizgig.training.optimizer_me import can_park_optimizer_state
    assert not can_park_optimizer_state(None)
    assert not can_park_optimizer_state(SimpleNamespace(_fizgig_packed_storage=True))
    assert can_park_optimizer_state(SimpleNamespace())
    shapes = [(128, 256), (256, 512)]
    rank = 8
    n = rank * sum(a+b for a,b in shapes)
    for opt in ("muon_me", "adamw_me", "lion_me", "ademamix_me", "puresoap"):
        fp = vram_plan.optimizer_components(SimpleNamespace(trainable_dtype="fp32"), shapes, rank, opt)
        bf = vram_plan.optimizer_components(SimpleNamespace(trainable_dtype="bf16"), shapes, rank, opt)
        assert bf["weights_gib"] == fp["weights_gib"]/2
        assert bf["state_gib"] == fp["state_gib"]
        assert fp["resident_gib"] - bf["resident_gib"] == 4*n/2**30
        assert bf["workspace_gib"] >= fp["workspace_gib"]
