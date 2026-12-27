"""Offline test models for Anima Base and its Qwen-Image VAE."""

import torch

from fizgig.anima.driver import DIT_CONFIG
from fizgig.anima.model import Anima, LLMAdapter
from fizgig.krea2.vae import AutoencoderKLQwenImage


def create_dit(num_blocks=28, **_kwargs):
    """Keep all 28 or 40 blocks and LoRA targets, with a narrow adapter for 1024-wide Qwen features."""
    config = {**DIT_CONFIG, "num_blocks": num_blocks, "model_channels": 32, "num_heads": 2, "adaln_lora_dim": 16,
              "crossattn_emb_channels": 32, "use_llm_adapter": False}
    dit = Anima(**config)
    dit.llm_adapter = LLMAdapter(source_dim=1024, target_dim=32, model_dim=32, num_layers=1,
                                 num_heads=2, self_attn=True)
    dit.use_llm_adapter = True
    return dit


def tiny_dit(device, num_blocks=28):
    dit = create_dit(num_blocks=num_blocks)
    # Match the split checkpoint loader, which leaves RoPE buffers in FP32.
    dit.load_state_dict({k: p.detach().bfloat16() for k, p in dit.named_parameters()},
                        strict=False, assign=True)
    return dit.eval().requires_grad_(False).to(device)


def tiny_vae(device):
    """Keep the real eightfold image compression and sixteen latent channels."""
    return AutoencoderKLQwenImage(base_dim=8).eval().requires_grad_(False).to(device, torch.bfloat16)
