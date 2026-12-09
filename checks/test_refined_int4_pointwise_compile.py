"""Compile only stateless tensor math around a packed Krea 2 block."""
import copy

import pytest
import torch

from fizgig.families import compile as compiler
from fizgig.krea2 import refined_int4_compile as cc, refined_int4_runtime as rt
from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
from test_refined_int4_runtime import payload


@pytest.mark.parametrize("replay", [False, True])
def test_refined_partial_compile_preserves_packed_forward_hooks_gradients_and_cache(monkeypatch, replay):
    monkeypatch.setattr(compiler, "ready_to_compile", lambda: True)
    _compile = torch.compile
    calls = []
    def cpu_compile(fn, *, fullgraph, options):
        calls.append(fn.__name__)
        assert options == compiler.EXACT_POINTWISE_COMPILE_OPTIONS
        return _compile(fn, backend="aot_eager", fullgraph=fullgraph)

    monkeypatch.setattr(torch, "compile", cpu_compile)
    with torch.random.fork_rng():
        torch.manual_seed(73)
        cfg = SingleMMDiTConfig(features=128, tdim=16, txtdim=16, heads=4, multiplier=2,
                                  layers=2, patch=1, channels=2, bias=False, txtlayers=1,
                                  txtheads=1, txtkvheads=1)
        direct = SingleStreamDiT(cfg, attn_mode="torch").eval().requires_grad_(False)
        compiled = copy.deepcopy(direct)
        latents = torch.randn(1, 2, 4, 4)
        cond = {"hidden_states": torch.randn(1, 3, 1, 16),
                "attention_mask": torch.tensor([[True, True, True]])}
    for model in (direct, compiled):
        for block in model.blocks:
            p, spec, _, _ = payload()
            # Real Frozen.apply on a packed projection with a scoped rotation
            # cache. Other tiny-model projections remain dense.
            block.attn.wq = torch.nn.Sequential(
                torch.nn.Linear(128, 16, bias=False), torch.nn.Linear(16, 128, bias=False))
            rt.install(block.attn.wq[0], p, spec, backend="torch")
            block.attn.wq[1].weight.data.fill_(.05)
            block.attn.wq[1].weight.requires_grad_(False)
            block.mlp.gate.weight.requires_grad_(True)
            rt.wrap_group(block.attn)
            rt.wrap_group(block.mlp)
        model._refined_int4 = True
    before = [b.forward for b in compiled.blocks]
    assert cc.enable(compiled)
    assert before == [b.forward for b in compiled.blocks]
    assert calls == ["_modulate", "_residual"]
    outputs = []
    for model in (direct, compiled):
        drv = Krea2Driver()
        if replay:
            drv.set_options({"training_method": "global_replay"})
        loss, _ = drv.training_loss(model, latents, cond, torch.Generator().manual_seed(91))
        if replay:
            drv.backward_training_loss()
        else:
            loss.backward()
        outputs.append((loss.detach(), [b.mlp.gate.weight.grad for b in model.blocks]))
        assert rt._budget.get() is None and rt._rotation.get() is None
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert all(torch.equal(x, y) for x, y in zip(outputs[0][1], outputs[1][1]))


def test_pointwise_compiler_rejection_can_retry_eager_without_state_mutation(monkeypatch):
    from torch._dynamo.exc import Unsupported
    calls = 0
    def fail(*_a):
        nonlocal calls
        calls += 1
        raise Unsupported("simulated compiler rejection")
    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: fail)
    run = cc._compile_math(cc._residual)
    x, gate, out = torch.tensor(1), torch.tensor(2), torch.tensor(3)
    with torch.no_grad():
        assert run(x, gate, out) == 7
    assert calls == 0     # previews and validation do not compile training helpers
    assert run(x, gate, out) == run(x, gate, out) == 7
    assert calls == 1


def test_nested_oom_is_not_retried(monkeypatch):
    from torch._dynamo.exc import InternalTorchDynamoError
    used = []
    def wrapped(*_a):
        try:
            raise torch.OutOfMemoryError("allocation failed")
        except torch.OutOfMemoryError as exc:
            raise InternalTorchDynamoError("compile failed") from exc
    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: wrapped)
    run = cc._compile_math(lambda *a: used.append(a))
    with pytest.raises(InternalTorchDynamoError):
        run(torch.ones(1))
    assert not used


def test_late_compile_failure_stops_without_mixing_replay_math(monkeypatch):
    from torch._dynamo.exc import Unsupported
    calls = []
    def backend(fn, *a, **kw):
        if fn is cc._modulate:
            return lambda x: x
        def fail(*_a):
            raise Unsupported("new shape")
        return fail
    def eager(x):
        calls.append(x)
    monkeypatch.setattr(torch, "compile", backend)
    state = {"active": True, "ran": False}
    a = cc._compile_math(cc._modulate, state)
    b = cc._compile_math(eager, state)
    a(torch.ones(1))
    with pytest.raises(RuntimeError, match="Restart"):
        b(torch.ones(1))
    assert not calls
