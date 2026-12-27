"""Offline SDXL smoke test. Run with the Mac environment's Python, or --device cpu for a control."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fizgig.families.sdxl import SDXL  # set up Fizgig before importing torch

import numpy as np
import torch


def tiny_vae(device):
    """Tiny random weights with SDXL's 8x downsampling and latent scaling."""
    from diffusers import AutoencoderKL
    return AutoencoderKL(
        block_out_channels=(16,) * 4, norm_num_groups=4, layers_per_block=1,
        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
        scaling_factor=0.13025,
    ).eval().requires_grad_(False).to(device)


def tiny_unet(device):
    """Keep SDXL's conditioning layout, attention paths and training dtype."""
    from diffusers import UNet2DConditionModel
    return UNet2DConditionModel(
        block_out_channels=(16, 32), layers_per_block=1, norm_num_groups=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=4, cross_attention_dim=32, use_linear_projection=True,
        addition_embed_type="text_time", addition_time_embed_dim=4, projection_class_embeddings_input_dim=40,
    ).requires_grad_(False).to(device, torch.bfloat16)


def tiny_encoders(device):
    """Use the packaged tokenizer and two small CLIP encoders in place of a downloaded checkpoint."""
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from fizgig.sdxl import driver
    folder = Path(driver.__file__).resolve().parents[1] / "assets" / "clip_tokenizer"
    tokenizer = CLIPTokenizer.from_pretrained(str(folder), local_files_only=True)
    config = CLIPTextConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                            projection_dim=16, num_attention_heads=2, num_hidden_layers=2,
                            eos_token_id=tokenizer.eos_token_id)
    pipe = SimpleNamespace(tokenizer=tokenizer, tokenizer_2=tokenizer,
                           text_encoder=CLIPTextModel(config).to(torch.bfloat16),
                           text_encoder_2=CLIPTextModelWithProjection(config).to(torch.bfloat16))
    with patch.object(driver, "single_file_cache_first", return_value=pipe):
        return driver._TextEncoders("tiny", device)


def smoke(device):
    from fizgig.families.lora import FamilyLoRA
    from fizgig.training.numerical_safety import checked_clip_grad_norm, require_finite
    from fizgig.training.optimizers import create_optimizer
    from fizgig.training.state_safety import capture_global_rng, restore_global_rng

    torch.manual_seed(42)
    driver = SDXL.load_driver()
    vae = tiny_vae(device)
    unet = tiny_unet(device)
    driver.enable_gradient_checkpointing(unet)
    net = FamilyLoRA(unet, driver, device)
    net.add_trainable(rank=2, alpha=1)
    params = net.parameters()
    optimizer, _ = create_optimizer("adamw", params, lr=5e-5)

    image = np.random.default_rng(42).integers(256, size=(64, 64, 3), dtype=np.uint8)
    latent = driver.encode_images(vae, [image])[0][None].to(device)
    te = tiny_encoders(device)
    cond = driver.encode_text(te, ["a green square"])[0]
    driver.unload_text_encoder(te)
    loss, _ = driver.training_loss(unet, latent, cond, torch.Generator().manual_seed(42))
    require_finite(loss, "smoke test loss")
    loss.backward()
    norm = checked_clip_grad_norm(params, 1.0, "smoke test")
    before = [p.detach().clone() for p in params]
    optimizer.step()
    if not float(norm) > 0 or all(torch.equal(p, b) for p, b in zip(params, before)):
        raise RuntimeError("No LoRA update")

    rng = capture_global_rng()
    draw = torch.rand(8, device=device)
    restore_global_rng(rng)
    if not torch.equal(draw, torch.rand(8, device=device)):
        raise RuntimeError("RNG state did not round-trip")

    result = driver.generate(unet.eval(), cond, 64, 64, steps=2, seed=42, cfg=3)
    require_finite(result, "smoke test preview latents")
    preview = driver.decode(vae, result, 64, 64)
    if preview.size != (64, 64):
        raise RuntimeError(f"Unexpected preview size {preview.size}")
    print(f"SDXL smoke test passed on {device} with torch {torch.__version__} (tiny random models).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable. Run this check on an Apple silicon Mac.")
    torch.set_num_threads(1)
    smoke(torch.device(args.device))
