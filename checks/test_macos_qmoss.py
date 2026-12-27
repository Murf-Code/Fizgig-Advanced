"""Small offline checks for the Qwen Image 2.1 and MOSS-Image BF16 paths."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fizgig.families.lora import FamilyLoRA
from fizgig.families.registry import get
from fizgig.flux3 import autoencoder
from fizgig.moss_image import embedder as moss_te
from fizgig.moss_image.model import MOSSImageDiT, _time_embedding
from fizgig.qwen_image21 import embedder as qwen_te
from fizgig.qwen_image21.model import QwenImage21DiT, Rope3D, apply_rotary_emb_complex
from fizgig.qwen_image21.vae import AutoencoderKLQwenImage21


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def test_mps_bf16_encoder_planning(monkeypatch):
    monkeypatch.delenv("FIZGIG_TE_FROM_FILE", raising=False)
    device = torch.device("mps:0")
    moss = get("moss_image").load_driver()
    with patch("fizgig.families.quant.free_vram_gb", side_effect=AssertionError("CUDA probe")), \
            patch.object(qwen_te, "Qwen21TextEncoder") as qwen, \
            patch.object(moss, "from_pretrained", return_value=Mock(chat_template="test")), \
            patch.object(moss_te, "MOSSTextEncoder") as encoder:
        get("qwen_image21").load_driver().load_text_encoder("qwen", device)
        qwen.assert_called_once_with("qwen", device=device, int8=False)
        moss.load_text_encoder("moss", device)
        assert encoder.call_args.kwargs["stream"] and encoder.call_args.kwargs["from_file"]
        assert moss_te.from_file_wanted(32, unified_memory=True) and not moss_te.from_file_wanted(32)
        monkeypatch.setenv("FIZGIG_TE_FROM_FILE", "0")
        moss.load_text_encoder("moss", device)
        assert not encoder.call_args.kwargs["stream"]
    args = SimpleNamespace(batch_size=None)
    moss.cache_stage("text", [], args, device, None)
    assert args.batch_size == 32


def test_mps_rejects_renamed_convrot(tmp_path):
    path = str(tmp_path / "renamed.safetensors")
    save_file({"language_model.layers.0.proj.comfy_quant": torch.zeros(1, dtype=torch.uint8)}, path)
    with pytest.raises(ValueError, match="BF16"):
        get("qwen_image21").load_driver().load_planned(path, "mps", "bf16", 0)
    with pytest.raises(ValueError, match="BF16"):
        get("moss_image").load_driver().load_dit(path, "mps")
    with pytest.raises(ValueError, match="BF16"):
        moss_te.MOSSTextEncoder(path, "mps", stream=True, from_file=True)


def test_moss_streamed_bf16_encoder_matches_resident(tmp_path):
    cfg = dict(moss_te.QWEN35_9B, vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
               num_attention_heads=2, num_key_value_heads=1, head_dim=16, full_attention_interval=2,
               linear_key_head_dim=8, linear_num_key_heads=1, linear_num_value_heads=2, linear_value_head_dim=8)
    path = str(tmp_path / "text.safetensors")
    save_file(moss_te._Wrapper(cfg).bfloat16().state_dict(), path)
    tokenizer = Mock(chat_template="test", return_value={"input_ids": torch.tensor([[1, 2, 3, 4, 5]])})
    resident = moss_te.MOSSTextEncoder(path, DEVICE, tokenizer=tokenizer, cfg=cfg)
    streamed = moss_te.MOSSTextEncoder(path, DEVICE, tokenizer=tokenizer, cfg=cfg, stream=True, from_file=True)
    expected = resident.encode(["a", "b"])
    for _ in range(2):  # A second call must re-load the released layers.
        torch.testing.assert_close(streamed.encode(["a", "b"]), expected)
        assert all(p.is_meta for p in streamed.model.layers.parameters())


@pytest.mark.parametrize("cls", [qwen_te.Qwen21TextEncoder, moss_te.MOSSTextEncoder])
def test_mps_encoder_unload(cls):
    encoder = cls.__new__(cls)
    encoder.device = torch.device("mps")
    model = encoder.model = Mock()
    with patch.object(torch.mps, "empty_cache") as release, patch.object(torch.cuda, "empty_cache") as cuda:
        encoder.unload()
    assert getattr(encoder, "model", None) is None
    model.to.assert_not_called()
    release.assert_called_once_with()
    cuda.assert_not_called()


@pytest.mark.parametrize("batched", [False, True])
def test_qwen_real_rotations_and_gradients(batched):
    rope = Rope3D(10000, (4, 6, 6))
    mask = torch.tensor([False, False, False, True, True, True, True])
    ref = rope([(1, 2, 2)], mask, "cpu")
    if batched:
        ref = torch.stack([ref, rope([(1, 2, 2)], mask, "cpu", torch.tensor([1, 1, 0, 1, 1, 1, 1]))])
    x = torch.randn(2, 7, 3, 16, requires_grad=True)
    expected = apply_rotary_emb_complex(x, ref)
    actual = apply_rotary_emb_complex(x, torch.view_as_real(ref))
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(expected, x, grad)[0])


def test_moss_time_and_text_math():
    times = torch.tensor([0.0, 1.0, 416.5, 1000.0])
    torch.testing.assert_close(_time_embedding(times.to(DEVICE), 256).cpu(), _time_embedding(times, 256))
    # Exercise multiple chunks and a padded tail in the Qwen3.5 text encoder.
    g = torch.Generator().manual_seed(5)
    inputs = [torch.randn(1, 17, 2, 4, generator=g).bfloat16() for _ in range(3)]
    inputs += [-torch.rand(1, 17, 2, generator=g), torch.rand(1, 17, 2, generator=g)]
    expected = moss_te.chunk_gated_delta_rule(*inputs, chunk_size=8)
    actual = moss_te.chunk_gated_delta_rule(*(x.to(DEVICE) for x in inputs), chunk_size=8)
    torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.01)


@pytest.mark.parametrize("family", ["qwen_image21", "moss_image"])
def test_checkpointed_lora_update_and_preview(family):
    torch.manual_seed(7)
    if family == "qwen_image21":
        dit = QwenImage21DiT(num_layers=2, attention_head_dim=16, num_attention_heads=2, context_in_dim=24,
                             axes_dims_rope=(4, 6, 6))
        vae = AutoencoderKLQwenImage21(base_dim=8, decoder_base_dim=8, num_res_blocks=1).bfloat16()
    else:
        dit = MOSSImageDiT(dim=64, ffn_dim=96, num_heads=4, num_layers=2, text_dim=24, freq_dim=32)
        with patch.object(autoencoder, "CH", 32):
            vae = autoencoder.AutoEncoder(decoder_ch=32)
    vae.to(DEVICE).eval().requires_grad_(False)
    dit.to(DEVICE, torch.bfloat16).eval().requires_grad_(False)
    driver = get(family).load_driver()
    driver.set_options({})
    driver.enable_gradient_checkpointing(dit)
    net = FamilyLoRA(dit, driver, DEVICE)
    net.add_trainable(rank=2, alpha=1)
    params = net.parameters()
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    before = [p.detach().clone() for p in params]
    image = np.random.default_rng(1).integers(256, size=(64, 64, 3), dtype=np.uint8)
    latent = driver.encode_images(vae, [image])[0][None].to(DEVICE)
    assert latent.shape == driver.initial_noise(1, 64, 64).shape
    hidden = torch.randn(5, 24).bfloat16()
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        loss, _ = driver.training_loss(dit, latent, {"hidden_states": hidden[None]}, torch.Generator().manual_seed(8))
    assert loss.device.type == DEVICE.type and torch.isfinite(loss)
    loss.backward()
    assert torch.nn.utils.clip_grad_norm_(params, 1.0).isfinite()
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, before))
    preview = driver.generate(dit, {"hidden_states": hidden}, 64, 64, steps=2, seed=42, cfg=2,
                              neg_cond={"hidden_states": hidden[:2]})
    assert preview.device.type == DEVICE.type and torch.isfinite(preview).all()
    assert driver.decode(vae, preview, 64, 64).size == (64, 64)
