"""Offline miniature transformers and VAEs for the Mac validation runner.

Keep the real latent dimensions, driver calls and LoRA targets. Substitute deterministic
text features for the multi-billion-parameter text encoders and their online tokenizers.
"""
from unittest.mock import patch

import torch


class FixedTextEncoder:
    def encode(self, prompts):
        return [torch.randn(5, 24, generator=torch.Generator().manual_seed(sum(prompt.encode()))).bfloat16()
                for prompt in prompts]

    def unload(self):
        pass


def tiny_dit(family):
    if family in ("zimage", "zimage_base"):
        from fizgig.zimage.model import ZImageTransformer2DModel
        model = ZImageTransformer2DModel(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, n_kv_heads=4,
                                         cap_feat_dim=24, axes_dims=(8, 4, 4), axes_lens=(128, 32, 32))
        # Z-Image leaves the pad tokens uninitialised until loading its checkpoint.
        for param in model.parameters():
            torch.nn.init.normal_(param, std=.05)
        return model
    if family == "flux3":
        from fizgig.flux3.model import Flux3DiT
        return Flux3DiT()
    if family == "qwen_image21":
        from fizgig.qwen_image21.model import QwenImage21DiT
        return QwenImage21DiT(num_layers=2, attention_head_dim=16, num_attention_heads=2,
                              context_in_dim=24, axes_dims_rope=(4, 6, 6))
    if family == "moss_image":
        from fizgig.moss_image.model import MOSSImageDiT
        return MOSSImageDiT(dim=64, ffn_dim=96, num_heads=4, num_layers=2, text_dim=24, freq_dim=32)
    raise ValueError(family)


def tiny_vae(family):
    if family in ("zimage", "zimage_base"):
        from diffusers import AutoencoderKL
        return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=16, block_out_channels=(16,) * 4,
                             down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                             layers_per_block=1, norm_num_groups=4)
    if family == "qwen_image21":
        from fizgig.qwen_image21.vae import AutoencoderKLQwenImage21
        return AutoencoderKLQwenImage21(base_dim=8, decoder_base_dim=8, num_res_blocks=1).bfloat16()
    from fizgig.flux3 import autoencoder
    with patch.object(autoencoder, "CH", 32):
        return autoencoder.AutoEncoder(decoder_ch=32)


def prepare_image(stack, family, driver, device):
    if family == "flux3":
        from fizgig.flux3 import model, sampling
        for name, value in dict(HIDDEN=64, HEADS=4, DEPTH=1, DEPTH_SINGLE=2, AXES_DIM=(4, 4, 4, 4)).items():
            stack.enter_context(patch.object(model, name, value))
        stack.enter_context(patch.dict(model.IN_CHANNELS, text=24))
        if device == "cpu":
            # The driver only autocasts on accelerators. Match its BF16 context on Linux.
            stack.enter_context(patch.object(sampling, "model_autocast",
                                             lambda dev: torch.autocast(dev.type, dtype=torch.bfloat16)))

    def load_dit(self, path, device):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            return tiny_dit(family).to(device, torch.bfloat16).eval().requires_grad_(False)

    def load_vae(self, path, device):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            return tiny_vae(family).to(device).eval().requires_grad_(False)

    stack.enter_context(patch.object(driver, "load_dit", load_dit))
    stack.enter_context(patch.object(driver, "load_vae", load_vae))
    stack.enter_context(patch.object(driver, "load_text_encoder", lambda *_: FixedTextEncoder()))


def training_adapter(desc, root):
    """Exercise the frozen adapter path with a distinct, nonzero rank-one file."""
    from fizgig.families.lora import FamilyLoRA

    path = str(root / "frozen.safetensors")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(2025)
        driver = desc.load_driver()
        net = FamilyLoRA(driver.load_dit("tiny", "cpu"), driver, "cpu")
        net.add_trainable(rank=1, alpha=1)
        for p in net.parameters():
            p.normal_(std=.01)
        net.save(path)
    return path
