"""Krea 2's opt-in native Flash GQA: mask semantics, dispatch and training parity."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import fizgig.krea2.attention as ka
import fizgig.krea2.model as km


def _setup(mask, *, requested=True, mode="torch", split=False, device="cpu", dtype=torch.float32):
    dit = SimpleNamespace(native_gqa=requested, attn_mode=mode, split_attn=split)
    img_len = 3
    combined = torch.randn(len(mask), img_len + len(mask[0]), 16, device=device, dtype=dtype)
    pos = torch.zeros(len(mask), combined.shape[1], 3, device=device)
    return km.SingleStreamDiT._prepare_main_attention(dit, combined, pos, img_len,
                                                     torch.tensor(mask, device=device, dtype=torch.bool))


@pytest.mark.parametrize("mask", [
    [[1, 1, 0, 0]], [[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 1, 1, 1]], [[0, 0, 0, 0]],
])
def test_exact_uniform_prefix_and_default_shape(monkeypatch, mask):
    monkeypatch.setattr(km, "native_gqa_available", lambda _: True)
    monkeypatch.setattr(ka, "COMPILED_BLOCKS", True)
    combined, pos, params = _setup(mask)
    assert combined.shape[1] == pos.shape[1] == 3 + len(mask[0])
    assert params.native_gqa_seqlen == 3 + sum(mask[0])
    combined, pos, params = _setup(mask, requested=False)
    assert combined.shape[1] == pos.shape[1] == 256
    assert params.native_gqa_seqlen is None


@pytest.mark.parametrize("mask,kwargs", [
    ([[1, 0, 0], [1, 1, 0]], {}),
    ([[1, 0, 1]], {}),
    ([[1, 0, 0]], {"split": True}),
    ([[1, 0, 0]], {"mode": "flash"}),
])
def test_ineligible_batch_keeps_normal_shape(monkeypatch, mask, kwargs):
    monkeypatch.setattr(km, "native_gqa_available", lambda _: True)
    combined, pos, params = _setup(mask, **kwargs)
    assert combined.shape[1] == pos.shape[1] == 256
    assert params.native_gqa_seqlen is None


def test_cpu_keeps_normal_path():
    combined, _, params = _setup([[1, 1, 0, 0]])
    assert combined.shape[1] == 256
    assert params.native_gqa_seqlen is None


def _qkv(device="cpu", dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(417)
    return [torch.randn(2, 7, h, 16, device=device, dtype=dtype, generator=generator).requires_grad_()
            for h in (4, 2, 2)]


def _tensors(params, device="cpu", dtype=torch.float32):
    qkv = _qkv(device, dtype)
    out = ka.attention(*qkv, attn_params=params)
    grads = torch.autograd.grad(out[:, :5].square().sum(), qkv)
    return out, grads


def test_forward_and_grad_parity_without_expanding_native_heads(monkeypatch):
    calls = []
    monkeypatch.setattr(km, "native_gqa_available", lambda _: True)
    monkeypatch.setattr(ka, "COMPILED_BLOCKS", True)
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda _backend: contextlib.nullcontext())
    real_sdpa = F.scaled_dot_product_attention

    def record(q, k, v, **kwargs):
        calls.append((q.shape, k.shape, v.shape, kwargs))
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    _, _, native = _setup([[1, 1, 0, 0]] * 2)
    ordinary = ka.AttentionParams.create_attention_params_from_mask(
        "torch", False, 3, torch.tensor([[True, True, False, False]] * 2))
    orig, orig_grad = _tensors(ordinary)
    fast, fast_grad = _tensors(native)
    assert calls[-1][0][1:3] == (4, 5)
    assert calls[-1][1][1:3] == calls[-1][2][1:3] == (2, 5)
    assert calls[-1][3] == {"dropout_p": 0.0, "enable_gqa": True}
    assert not fast[:, 5:].count_nonzero()
    torch.testing.assert_close(fast[:, :5], orig[:, :5])
    for a, b in zip(fast_grad, orig_grad):
        torch.testing.assert_close(a, b)


def test_unavailable_flash_falls_back_to_masked_attention(monkeypatch):
    monkeypatch.setattr(km, "native_gqa_available", lambda _: True)
    monkeypatch.setattr(ka, "COMPILED_BLOCKS", True)
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda _backend: contextlib.nullcontext())
    real_sdpa = F.scaled_dot_product_attention
    calls = []

    def record(q, k, v, **kwargs):
        calls.append((k.shape[1], kwargs.get("attn_mask"), kwargs.get("enable_gqa")))
        if kwargs.get("enable_gqa"):
            raise RuntimeError("No available kernel. Aborting execution.")
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    _, _, params = _setup([[1, 1, 0, 0]] * 2)
    expected, expected_grad = _tensors(ka.AttentionParams.create_attention_params_from_mask(
        "torch", False, 3, torch.tensor([[True, True, False, False]] * 2)))
    actual, actual_grad = _tensors(params)
    assert calls[-2] == (2, None, True)
    assert calls[-1][0] == 4 and calls[-1][1] is params.attention_mask and calls[-1][2] is None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_unrelated_kernel_failures_are_not_swallowed(monkeypatch):
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda _backend: contextlib.nullcontext())

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(F, "scaled_dot_product_attention", broken)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        ka._native_flash_gqa(*_qkv(), 0)


def test_flash_selection_context_is_traceable():
    # PyTorch also implements ungrouped CPU FlashAttention: it is enough to
    # check that Dynamo traces the real Flash-only context without a graph break.
    q, k, v = (torch.randn(2, 4, 5, 16) for _ in range(3))
    expected = ka._native_flash_gqa(q, k, v, 0)
    if expected is None:
        pytest.skip("this Torch build does not expose CPU FlashAttention")
    compiled = torch.compile(ka._native_flash_gqa, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v, 0), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA FlashAttention hardware")
def test_cuda_flash_forward_and_backward(monkeypatch):
    device, dtype = "cuda", torch.bfloat16
    if not ka.native_gqa_available(torch.empty(0, device=device, dtype=dtype)):
        pytest.skip("native NVIDIA FlashAttention unavailable")
    monkeypatch.setattr(ka, "COMPILED_BLOCKS", True)
    compiled = torch.compile(ka.attention, backend="eager", fullgraph=True)
    for valid_caption in (1, 2, 3):
        mask = [[1] * valid_caption + [0] * (4 - valid_caption)] * 2
        _, _, native = _setup(mask, device=device, dtype=dtype)
        ordinary = ka.AttentionParams.create_attention_params_from_mask(
            "torch", False, 3, torch.tensor(mask, device=device, dtype=torch.bool))
        qkv = _qkv(device, dtype)
        prefix = native.native_gqa_seqlen
        assert prefix == 3 + valid_caption
        # Verify the fused kernel actually ran, rather than allowing the attention fallback
        # to satisfy the allclose check.
        direct = ka._native_flash_gqa(*(x[:, :prefix].transpose(1, 2) for x in qkv), 0)
        assert direct is not None
        trained = compiled(*qkv, attn_params=native)[:, :prefix]
        torch.testing.assert_close(trained, direct.transpose(1, 2).flatten(2), atol=0, rtol=0)
        g = torch.autograd.grad(trained.float().square().sum(), qkv)
        baseline = ka.attention(*qkv, attn_params=ordinary)[:, :prefix]
        reference_grads = torch.autograd.grad(baseline.float().square().sum(), qkv)
        torch.testing.assert_close(direct.transpose(1, 2).flatten(2), baseline, atol=.025, rtol=.025)
        for a, b in zip(g, reference_grads):
            torch.testing.assert_close(a, b, atol=.06, rtol=.06)


def test_global_replay_uses_the_same_unpadded_attention_as_standard(monkeypatch):
    import copy
    from fizgig.krea2.driver import Krea2Driver

    used = []
    monkeypatch.setattr(km, "native_gqa_available", lambda _: True)
    def math_gqa(q, k, v, dropout):
        used.append((q.shape[-2], k.shape[1]))
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, enable_gqa=True)
    monkeypatch.setattr(ka, "_native_flash_gqa", math_gqa)
    cfg = km.SingleMMDiTConfig(features=64, tdim=16, txtdim=16, heads=4, kvheads=2,
                              multiplier=2, layers=2, patch=1, channels=2, bias=True,
                              txtlayers=1, txtheads=1, txtkvheads=1)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        direct = km.SingleStreamDiT(cfg, attn_mode="torch", split_attn=False).eval().requires_grad_(False)
        for block in direct.blocks:
            block.mlp.gate.weight.requires_grad_(True)
        direct.native_gqa = True
        replay = copy.deepcopy(direct)
        latents = torch.randn(1, 2, 4, 4)
        cond = {"hidden_states": torch.randn(1, 3, 1, 16),
                "attention_mask": torch.tensor([[True, True, False]])}
    d_direct, d_replay = Krea2Driver(), Krea2Driver()
    d_replay.set_options({"training_method": "global_replay"})
    a, _ = d_direct.training_loss(direct, latents, cond, torch.Generator().manual_seed(1234))
    b, _ = d_replay.training_loss(replay, latents, cond, torch.Generator().manual_seed(1234))
    a.backward()
    d_replay.backward_training_loss()
    assert used and all(seq == 18 and kv == 2 for seq, kv in used)
    torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)
    for u, v in zip(direct.blocks, replay.blocks):
        torch.testing.assert_close(u.mlp.gate.weight.grad, v.mlp.gate.weight.grad, rtol=2e-2, atol=2e-3)


def test_opted_in_int8_attention_keeps_ordinary_shape_policy(monkeypatch):
    monkeypatch.setattr(ka, "_HIP", False)
    monkeypatch.setattr(ka._int8_attention, "wanted", lambda: True)
    simulated = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cuda"))
    assert not ka.native_gqa_available(simulated)
