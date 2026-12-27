"""Standard LoRA for Z-Image and Flux 3, using MPS when available. No checkpoint downloads."""
import pytest
import torch

from fizgig.families import quant
from fizgig.families.lora import FamilyLoRA
from fizgig.families.registry import get
from fizgig.flux3 import embedder, sampling
from fizgig.flux3 import model as flux
from fizgig.zimage import pipeline
from fizgig.zimage import model as zimage


@pytest.mark.parametrize("family, module, name", [
    ("zimage", pipeline, "TextEncoder"),
    ("zimage_base", pipeline, "TextEncoder"),
    ("flux3", embedder, "Flux3TextEncoder"),
])
def test_encoder_uses_bf16_and_releases_mps_cache(monkeypatch, family, module, name):
    driver = get(family).load_driver()
    encoder = object.__new__(getattr(module, name))
    encoder.device = torch.device("mps")
    encoder.model = object()
    monkeypatch.setattr(module, name, lambda path, device, int8: int8)
    monkeypatch.setattr(quant, "free_vram_gb", lambda: pytest.fail("queried CUDA VRAM on Metal"))
    assert driver.load_text_encoder("unused", encoder.device) is False
    monkeypatch.setattr(quant, "free_vram_gb", lambda: 5.0)
    assert driver.load_text_encoder("unused", "cuda") is True
    released = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: released.append(getattr(encoder, "model", None)))
    driver.unload_text_encoder(encoder)
    assert released == [None]


def test_zimage_real_rotations_match_complex_forward_and_backward():
    x = torch.randn(2, 8, 3, 16, requires_grad=True)
    ids = torch.randint(0, 12, (16, 3))
    table = zimage.RopeEmbedder(axes_dims=(8, 4, 4), axes_lens=(12, 12, 12))
    angles = table(ids).view(2, 8, 8)
    actual = zimage.apply_rotary_emb(x, torch.view_as_real(angles))
    reference = zimage.apply_rotary_emb(x, angles)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(reference, x, grad)[0])


def test_flux3_autocast_uses_metal(monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda device, dtype: (device, dtype))
    assert sampling.model_autocast(torch.device("mps")) == ("mps", torch.bfloat16)


@pytest.mark.parametrize("family", ["zimage", "zimage_base", "flux3"])
def test_tiny_bf16_lora_step_and_preview(monkeypatch, family):
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    driver = get(family).load_driver()
    driver.set_options({})
    if family == "flux3":
        for k, v in dict(HIDDEN=64, HEADS=4, DEPTH=1, DEPTH_SINGLE=2, AXES_DIM=(4, 4, 4, 4)).items():
            monkeypatch.setattr(flux, k, v)
        monkeypatch.setitem(flux.IN_CHANNELS, "text", 24)
        dit = flux.Flux3DiT()
        token_key, channels, size = "tokens", 128, 4
    else:
        dit = zimage.ZImageTransformer2DModel(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4,
                n_kv_heads=4, cap_feat_dim=24, axes_dims=(8, 4, 4), axes_lens=(128, 32, 32))
        for param in dit.parameters():
            torch.nn.init.normal_(param, std=.05)
        token_key, channels, size = "cap", 16, 8
    dit.to(device, torch.bfloat16).requires_grad_(False).train()
    driver.enable_gradient_checkpointing(dit)
    adapter = FamilyLoRA(dit, driver)
    adapter.add_trainable(rank=2, alpha=2)
    params = adapter.parameters()
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0, foreach=False)
    before = [p.detach().clone() for p in params]
    x = torch.randn(2, channels, size, size).to(device)
    conds = [{token_key: torch.randn(n, 24).bfloat16()} for n in (5, 37)]
    rng = torch.Generator().manual_seed(42)
    # Flux 3's CPU reference needs external autocast. MPS uses the real driver context.
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=device.type == "cpu" and family == "flux3"):
        loss, _ = driver.training_loss_batch(dit, x, driver.stack_conds(conds), rng)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, before))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=device.type == "cpu" and family == "flux3"):
        pred = driver.generate(dit.eval(), conds[0], 64, 64, steps=2, seed=42, cfg=3, neg_cond=conds[1])
        single, _ = driver.training_loss(dit, x[:1], conds[0], rng)
    assert pred.shape == x[:1].shape and torch.isfinite(pred).all() and torch.isfinite(single)
