"""Opt-in native replay compile keeps the reverse scheduler and mutable ring eager."""
import copy
import sys
from types import SimpleNamespace

import pytest
import torch

from checks.test_krea2_global_replay import _tiny_dit
from checks.test_send_only_swap import _int8, _one_thread  # noqa: F401
from fizgig.families import compile as compiler, form, launch
from fizgig.families.krea2 import KREA2
from fizgig.families.lora import LoRALinear, TRAINABLE
from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.offloading import LoRAStreamOffloader


def _driver(method):
    driver = Krea2Driver()
    driver.description = KREA2
    driver.set_options({"training_method": method})
    return driver


def _model(precision):
    torch.manual_seed(1024)
    model = _tiny_dit(layers=6).train().requires_grad_(False)
    if precision == "int8":
        _int8(model, model.blocks)
    wrapped = {}
    for index, block in enumerate(model.blocks):
        layer = LoRALinear(block.mlp.gate)
        layer.add(TRAINABLE, rank=2, alpha=2, trainable=True)
        torch.nn.init.normal_(layer.adapters[TRAINABLE][1].weight, std=0.02)
        block.mlp.gate = layer
        wrapped[f"blocks.{index}.mlp.gate"] = layer
    return model, SimpleNamespace(wrapped=wrapped)


def _reset_lora(driver, dit, net, selective):
    if selective:
        driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=2)
    return [p for b in dit.blocks for p in b.mlp.gate.adapters[TRAINABLE].parameters()]


@pytest.fixture
def dynamo_budget():
    torch._dynamo.reset()
    config = torch._dynamo.config
    limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    total = "accumulated_recompile_limit" if hasattr(config, "accumulated_recompile_limit") else "accumulated_cache_size_limit"
    with config.patch({limit: 128, total: 256}):
        yield
    torch._dynamo.reset()


@pytest.mark.parametrize("precision,method,swap", [
    ("bf16", "global_replay", 0),
    ("int8", "global_replay", 0),
    ("int8", "global_replay", 3),
    ("bf16", "selective_global_replay_h2d", 3),
    ("int8", "selective_global_replay_h2d", 3),
])
def test_native_compile_matches_replay_updates_and_selective_reactivation(monkeypatch, dynamo_budget, precision, method, swap):
    monkeypatch.setattr(compiler, "ready_to_compile", lambda *_a, **_kw: True)
    real_compile = torch.compile
    graphs = []
    eager_backend = torch._dynamo.lookup_backend("aot_eager")

    def backend(gm, inputs):
        graphs.append(gm)
        return eager_backend(gm, inputs)

    def compile_cpu(forward, *, fullgraph, options):
        assert options == compiler.EXACT_POINTWISE_COMPILE_OPTIONS
        return real_compile(forward, fullgraph=fullgraph, backend=backend)

    monkeypatch.setattr(torch, "compile", compile_cpu)
    eager, eager_net = _model(precision)
    dit, net = copy.deepcopy((eager, eager_net))
    driver, reference = _driver(method), _driver(method)
    selective = driver.selective_global_replay
    if swap:
        for d, m in ((driver, dit), (reference, eager)):
            d.enable_block_swap(m, swap, "cpu", supports_backward=True, send_only=True)
            assert isinstance(m.offloader, LoRAStreamOffloader) and m.offloader.S > m.offloader.B
    params = _reset_lora(driver, dit, net, selective)
    expected = _reset_lora(reference, eager, eager_net, selective)
    a, b = torch.optim.SGD(params, lr=0.03), torch.optim.SGD(expected, lr=0.03)
    slots = tuple(dit.blocks)
    assert driver.compile_blocks(dit, "outside", swap, replay_precision=precision)
    assert tuple(dit.blocks) == slots and not any(getattr(m, "_handles_checkpointing", False) for m in slots)

    for step in range(3):
        if selective:
            # Exercise full probes and pausing/restarting a different pattern under the same graph cache.
            active = set(range(6)) if step == 0 else ({0, 2, 4} if step == 1 else {1, 2, 3, 5})
            for d in (driver, reference):
                d._selective_active = active
                d._set_selective_active_parameters()
        gen = torch.Generator().manual_seed(871 + step)
        x = torch.randn(1, 2, 4, 4, generator=gen)
        c = dict(hidden_states=torch.randn(1, 3, 1, 16, generator=gen),
                 attention_mask=torch.tensor([[True, True, step % 2 == 0]]))
        a.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)
        actual, _ = driver.training_loss(dit, x, c, torch.Generator().manual_seed(7 + step))
        baseline, _ = reference.training_loss(eager, x, c, torch.Generator().manual_seed(7 + step))
        if precision == "int8":
            torch.testing.assert_close(actual, baseline, rtol=0.003, atol=1e-6)
        else:
            assert torch.equal(actual, baseline)
        driver.backward_training_loss()
        reference.backward_training_loss()
        assert driver._pending_block_local is None
        for p, q in zip(params, expected):
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                if precision == "int8":
                    # CPU AOTAutograd can reassociate BF16 terms in the quantized backward.
                    # Bound relative L2 error tightly enough to catch stale/swapped ring weights.
                    diff = (p.grad - q.grad).norm()
                    assert diff <= 0.025 * q.grad.norm() + 1e-8
                else:
                    assert torch.equal(p.grad, q.grad)
        a.step(); b.step()
        for p, q in zip(params, expected):
            if precision == "int8":
                torch.testing.assert_close(p, q, rtol=0, atol=4e-6)
            else:
                assert torch.equal(p, q)
        assert dit._replay_block_compile.active
    assert graphs


@pytest.mark.parametrize("precision,classic,refined", [
    (None, False, False), ("nf4", False, False), ("refined_int4", False, True),
    ("int8", True, False), ("bf16", True, False),
])
def test_replay_declines_non_opt_in_unqualified_precision_or_classic(monkeypatch, precision, classic, refined):
    def fail(*_a, **_kw):
        pytest.fail("Replay compile should not have invoked the backend")

    monkeypatch.setattr(compiler, "ready_to_compile", fail)
    model = SimpleNamespace(blocks_to_swap=4 if classic else 0, offloader=object(), _refined_int4=refined)
    assert not _driver("global_replay").compile_blocks(model, replay_precision=precision)


def test_compile_replay_graph_setup_declines_before_installing_any_wrapper(monkeypatch):
    from torch._dynamo.exc import Unsupported

    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    calls = []
    original = [b.forward for b in model]

    def setup(forward, **kwargs):
        calls.append(forward)
        if len(calls) == 2:
            raise Unsupported("synthetic setup miss")
        return forward

    monkeypatch.setattr(compiler, "ready_to_compile", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch, "compile", setup)
    assert not compiler.compile_replay_blocks(model, model, 0, True)
    assert not hasattr(model, "_replay_block_compile")
    assert [b.forward for b in model] == original


@pytest.mark.parametrize("unsupported", [False, True])
def test_compile_replay_never_retries_live_runtime_failures(monkeypatch, unsupported):
    from torch._dynamo.exc import Unsupported

    state = compiler.ReplayBlockCompile()
    state.active = True
    eager_calls = []

    def eager(x):
        eager_calls.append(x)
        return x

    def failed(*args):
        if unsupported:
            raise Unsupported("replay graph was unsupported")
        raise RuntimeError("device execution failed")

    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: failed)
    forward = state.wrap(eager, True)
    with torch.no_grad():
        assert forward(1) == 1
    with pytest.raises(RuntimeError, match="Restart with Compile Blocks Off or Auto" if unsupported
                       else "device execution failed"):
        forward(9)
    assert eager_calls == [1]


def test_compile_replay_never_retries_nested_oom(monkeypatch):
    from torch._dynamo.exc import Unsupported

    state = compiler.ReplayBlockCompile()
    state.active = True

    def eager(*_args):
        pytest.fail("OOM must not retry with the same ring")

    def fail(*_args):
        try:
            raise torch.OutOfMemoryError("allocating a compiler buffer")
        except torch.OutOfMemoryError as oom:
            raise Unsupported("test nested failure") from oom

    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: fail)
    with pytest.raises(Unsupported):
        state.wrap(eager, True)(3)
    assert state.active


@pytest.mark.parametrize("choice", [None, "On", "Off"])
def test_web_command_round_trips_replay_compile_opt_in(tmp_path, choice):
    from fizgig.families.train import setup_parser
    values = {"KREA2_TRAINING_METHOD": "Global replay"}
    if choice:
        values["COMPILE_BLOCKS"] = choice
    opts = form.inputs(KREA2, values, models={}, python=sys.executable, repo_dir=str(tmp_path),
                       image_folder=str(tmp_path), cache_root=str(tmp_path), samples_dir=str(tmp_path))
    opts.update(DATASET_CONFIG=str(tmp_path / "dataset.toml"), LORA_OUTPUT_DIR=str(tmp_path), LORA_NAME="lora")
    command = launch.train_command(KREA2, opts, launch.LaunchPlan())
    args = setup_parser().parse_args(command[2:])
    assert args.compile_blocks == (choice or "auto").lower()
    assert "training_method=global_replay" in args.family_option
