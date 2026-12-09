"""Opt-in Krea 2 compile must preserve Advanced's eager ring waits and checkpoint schedule."""
import types

import pytest
import torch

from checks.test_send_only_swap import _krea, _krea_fwd, _one_thread, _same, _train, _val  # noqa: F401
from fizgig.families import compile as compiler
from fizgig.families.krea2 import KREA2
from fizgig.krea2 import attention, offloading
from fizgig.krea2.driver import Krea2Driver


@pytest.mark.parametrize("int8", [False, True])
def test_compile_keeps_ring_modules_hooks_and_recompute_waits(monkeypatch, int8):
    monkeypatch.setattr(attention, "COMPILED_BLOCKS", False)
    monkeypatch.setattr(compiler, "ready_to_compile", lambda *_a, **_kw: True)
    model = _krea("send", int8=int8)
    reference = _train(_krea("none", int8=int8), _krea_fwd, Krea2Driver())
    off = model.offloader
    waits = []
    original_wait = off.wait_for_block

    def wait(index):
        waits.append(index)
        return original_wait(index)

    monkeypatch.setattr(off, "wait_for_block", wait)
    compile_torch = torch.compile

    def compile_cpu(forward, *, fullgraph, options):
        assert options == {"triton.cudagraphs": False, "freezing": False}
        # AOTAutograd through real Dynamo: no Triton, native GPU or model download needed.
        return compile_torch(forward, fullgraph=fullgraph, backend="aot_eager")

    monkeypatch.setattr(torch, "compile", compile_cpu)
    blocks = tuple(model.blocks)
    hooks = tuple(off.remove_handles)
    driver = Krea2Driver()
    driver.description = KREA2
    assert driver.compile_blocks(model, "inside", model.blocks_to_swap, stream_swap=True)
    assert tuple(model.blocks) == blocks and tuple(off.remove_handles) == hooks
    assert not any(getattr(b, "_handles_checkpointing", False) for b in blocks)
    assert attention.COMPILED_BLOCKS
    # A resident block is never waited on in a swap hook. Seeing it twice in each
    # training step proves that the outer eager checkpoint waits again on recompute.
    resident = next(i for i in range(len(blocks)) if not off.is_stream[i])
    validate = _val(driver, model, _krea_fwd)

    def train_fwd(m, step):
        waits.clear()
        return _krea_fwd(m, step)

    def between(step):
        assert waits.count(resident) == 2
        validate(step)

    _same(_train(model, train_fwd, driver, between), reference)


@pytest.mark.parametrize("guard", ["not-opted-in", "classic", "refined", "replay", "no-checkpoint", "partial", "inference"])
def test_unsafe_or_unrequested_combinations_do_not_compile(monkeypatch, guard):
    monkeypatch.setattr(attention, "COMPILED_BLOCKS", False)
    driver = Krea2Driver()
    driver.description = KREA2
    off = object.__new__(offloading.LoRAStreamOffloader)
    off.supports_backward = True
    off.forward_only = guard == "inference"
    dit = types.SimpleNamespace(blocks=torch.nn.ModuleList([torch.nn.Linear(5, 5)]),
                                offloader=off if guard != "classic" else object(), _refined_int4=guard == "refined",
                                gradient_checkpointing=guard != "no-checkpoint", gc_off_blocks=int(guard == "partial"))
    if guard == "replay":
        monkeypatch.setattr(Krea2Driver, "global_replay", True)

    def unexpected(*_a, **_kw):
        pytest.fail("Unsafe/unrequested swap must not enter compilation")

    monkeypatch.setattr(torch, "compile", unexpected)
    assert not driver.compile_blocks(dit, blocks_to_swap=4, stream_swap=guard != "not-opted-in")
    assert not attention.COMPILED_BLOCKS


def test_unsupported_compiler_has_actionable_error_and_never_retries_in_eager(monkeypatch):
    from torch._dynamo.exc import Unsupported

    def fail(*args):
        raise Unsupported("test compiler error")

    def eager(*args):
        pytest.fail("Never retry with a potentially changed ring state")

    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: fail)
    wrapped = compiler._compile_stream_forward(eager, True)
    with pytest.raises(RuntimeError, match="Restart with Compile Blocks Off or Auto") as error:
        wrapped(torch.ones(1))
    assert isinstance(error.value.__cause__, Unsupported)
