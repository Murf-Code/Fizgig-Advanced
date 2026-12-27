"""Offline numerical and placement checks for the Anima Apple Silicon path."""

import warnings
from unittest.mock import Mock, patch

import numpy as np
import torch
from macos_anima_models import tiny_dit, tiny_vae

from fizgig.anima.driver import _TextEncoder
from fizgig.anima.model import Attention, RMSNorm
from fizgig.families.anima import ANIMA
from fizgig.families.lora import FamilyLoRA
from fizgig.modules import int8_attention


def test_mps_qwen_unload_releases_model_before_clearing_cache():
    encoder = _TextEncoder.__new__(_TextEncoder)
    encoder.device = torch.device("mps:0")
    model = encoder.model = Mock()

    def clear():
        assert not hasattr(encoder, "model")

    with patch.object(torch.mps, "empty_cache", side_effect=clear) as release, \
            patch.object(torch.cuda, "empty_cache") as cuda_release:
        encoder.unload()
    release.assert_called_once_with()
    cuda_release.assert_not_called()
    model.to.assert_not_called()


def test_mps_attention_bypasses_cuda_int8():
    layer = Attention(query_dim=8, n_heads=2, head_dim=4)
    # Check the device dispatch independently of the build's available hardware.
    qkv = [Mock(dtype=torch.bfloat16) for _ in range(3)]
    for t in qkv:
        t.transpose.return_value.device = torch.device("mps:0")
    with patch.object(layer, "compute_qkv", return_value=qkv), \
            patch.object(int8_attention, "attend", return_value=None) as int8, \
            patch.object(torch.nn.functional, "scaled_dot_product_attention",
                         return_value=torch.ones(1, 2, 3, 4)) as sdpa:
        result = layer(torch.zeros(1, 3, 8), attn_params=None)
    int8.assert_not_called()
    sdpa.assert_called_once_with(*(t.transpose.return_value for t in qkv))
    assert result.shape == (1, 3, 8)


def test_rmsnorm_explicit_fp32_under_bfloat16_autocast():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    layer = RMSNorm(4).to(device, torch.bfloat16)
    x = torch.tensor([[0.5, 2.0, -10.0, 81.25]], device=device, dtype=torch.bfloat16, requires_grad=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*autocast.*")
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            output = layer(x)
        output.sum().backward()
    expected = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + layer.eps)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected.bfloat16())
    assert torch.isfinite(x.grad).all()


def test_anima_tiny_checkpointed_gradient_and_vae():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    driver = ANIMA.load_driver()
    dit = tiny_dit(device)
    assert len(dit.blocks) == ANIMA.n_blocks
    driver.enable_gradient_checkpointing(dit)
    net = FamilyLoRA(dit, driver, device)
    net.add_trainable(rank=2, alpha=1)
    vae = tiny_vae(device)
    image = np.random.default_rng(42).integers(256, size=(64, 64, 3), dtype=np.uint8)
    latent = driver.encode_images(vae, [image])[0][None].to(device)
    assert latent.shape == (1, 16, 8, 8)
    g = torch.Generator().manual_seed(42)
    cond = {"qwen": torch.randn(4, 1024, generator=g).bfloat16(), "t5_ids": torch.tensor([3, 2, 1])}
    loss, _ = driver.training_loss(dit, latent, cond, g)
    assert loss.device.type == device.type and torch.isfinite(loss)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    assert torch.isfinite(norm) and norm > 0
    assert all(p.grad is None for p in dit.llm_adapter.parameters())
    preview = driver.generate(dit.eval(), cond, 64, 64, steps=2, seed=42, cfg=3)
    assert torch.isfinite(preview).all()
    assert driver.decode(vae, preview, 64, 64).size == (64, 64)
