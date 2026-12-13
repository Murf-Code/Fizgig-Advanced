"""CPU regressions for the selected packed Q4 runtime and scoped cache."""
import pytest
import torch

from fizgig.krea2 import refined_int4_runtime as rt


def payload():
    gen = torch.Generator().manual_seed(53)
    m, n = 16, 128
    codes = torch.randint(0, 15, (m, n), dtype=torch.uint8, generator=gen)
    scales = torch.rand((m, n // 64), generator=gen).bfloat16()
    packed = torch.cat(((codes[:, ::2] | (codes[:, 1::2] << 4)).flatten(),
                        scales.contiguous().view(torch.uint8).flatten()))
    return packed, {"codec": rt.NAME, "shape": [m, n], "group": 64}, codes, scales


@pytest.mark.parametrize("cache_mib", [0, 256])
def test_frozen_forward_backward(cache_mib):
    p, spec, codes, scales = payload()
    w = ((codes.reshape(16, 2, 64).bfloat16() - 7) * scales[..., None]).reshape(16, 128)
    assert torch.equal(rt.decode(p, spec, 0, 16), w)
    x = torch.randn(3, 128, generator=torch.Generator().manual_seed(91)).bfloat16().requires_grad_()
    dy = torch.randn(3, 16, generator=torch.Generator().manual_seed(92)).bfloat16()
    mod = torch.nn.Linear(128, 16, bias=False)
    rt.install(mod, p, spec, backend="torch")
    with rt.replay_scope(cache_mib):
        y = mod(x)
        assert torch.equal(y, torch.nn.functional.linear(rt.rotate(x.detach()), w))
        y.backward(dy)
    assert torch.equal(x.grad, rt.rotate((dy @ w).float()).bfloat16())
    assert mod.weight.grad is None
    assert rt._budget.get() is None


def test_rotation_reuse_and_mutation(monkeypatch):
    calls = []
    original = rt.rotate
    def count(x):
        calls.append(x)
        return original(x)
    monkeypatch.setattr(rt, "rotate", count)
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    with rt.rotation_scope():
        y = rt.forward_rotate(x)
        assert rt.forward_rotate(x) is y
        x.mul_(2)
        z = rt.forward_rotate(x)
        assert z is not y
        assert torch.equal(z, original(x))
    rt.forward_rotate(x)
    assert len(calls) == 3
    assert rt._rotation.get() is None


def test_scopes_restore_after_exception():
    with pytest.raises(RuntimeError):
        with rt.replay_scope(), rt.rotation_scope():
            raise RuntimeError("test")
    assert rt._budget.get() is None
    assert rt._rotation.get() is None


def test_packed_shape_guard():
    p, spec, _, _ = payload()
    with pytest.raises(ValueError, match="invalid execution archive"):
        rt.parts(p[:-1], spec)
    with pytest.raises(ValueError, match="shape mismatch"):
        rt.install(torch.nn.Linear(64, 16), p, spec, backend="torch")

@pytest.mark.parametrize("cache_mib", [0, 256])
def test_fp16_reference_forward_backward(cache_mib):
    p, spec, codes, scales = payload()
    w = ((codes.reshape(16, 2, 64).float() - 7) * scales.float()[..., None]).reshape(16, 128).half()
    assert torch.equal(rt.decode_fp16(p, spec, 0, 16, slab_bytes=128), w)
    x = torch.randn(3, 128, generator=torch.Generator().manual_seed(91)).half().requires_grad_()
    dy = torch.randn(3, 16, generator=torch.Generator().manual_seed(92)).half()
    mod = torch.nn.Linear(128, 16, bias=False)
    rt.install(mod, p, spec, backend="torch_fp16")
    h, hh = rt.fp16_matrices(x.device)
    with rt.replay_scope(cache_mib):
        y = mod(x)
        assert torch.equal(y, torch.nn.functional.linear((x.detach().reshape(-1,64) @ hh).reshape(x.shape), w))
        y.backward(dy)
    expected = ((dy.float() @ w.float()).reshape(-1,64) @ h).reshape(x.shape).half()
    assert torch.equal(x.grad, expected)
    assert mod.weight.grad is None
    assert rt._budget.get() is None


def test_fp16_reference_rejects_bf16_input():
    p, spec, _, _ = payload()
    mod = torch.nn.Linear(128, 16, bias=False)
    rt.install(mod, p, spec, backend="torch_fp16")
    with pytest.raises(ValueError, match="requires"):
        mod(torch.ones(1, 128, dtype=torch.bfloat16))
