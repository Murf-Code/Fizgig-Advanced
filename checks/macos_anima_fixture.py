"""Offline Anima split weights. Shrink dimensions, leaving the actual file loaders in place."""

from unittest.mock import patch

import torch
from macos_anima_models import create_dit, tiny_dit, tiny_vae
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from fizgig.anima import driver, model
from fizgig.anima.paths import split_paths
from fizgig.krea2 import vae_loader


def tokenizer_pair(folder):
    for name in ("tokenizer", "t5_tokenizer"):
        words = ["<pad>", "</s>", "<unk>", "a", "green", "square", "red"]
        if name == "t5_tokenizer":
            words[3:] = reversed(words[3:])
        tk = Tokenizer(models.WordLevel({k: n for n, k in enumerate(words)}, unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        if name == "t5_tokenizer":
            tk.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
        PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="</s>").save_pretrained(
            str(folder / name)
        )


def prepare_anima(stack, root, family="anima"):
    from fizgig.families.registry import get
    files = split_paths(root, family)
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    tokenizers = root / "training/anima-base-v1.0"
    tokenizer_pair(tokenizers)
    # Use the original Qwen feature width and a single transformer layer.
    config = dict(driver.QWEN3_06B, vocab_size=16, num_hidden_layers=1, intermediate_size=128,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        dit = tiny_dit("cpu", get(family).n_blocks)
        save_file({"net." + k: v for k, v in dit.state_dict().items() if "pos_embedder" not in k}, files[f"{family}_dit"])
        qwen = Qwen3Model(Qwen3Config(**config)).bfloat16()
        save_file({"model." + k: v for k, v in qwen.state_dict().items()}, files[f"{family}_text_encoder"])
        save_file(tiny_vae("cpu").state_dict(), files[f"{family}_vae"])
    stack.enter_context(patch.object(model, "Anima", create_dit))
    stack.enter_context(patch.object(driver, "QWEN3_06B", config))
    stack.enter_context(patch.object(driver, "QWEN_PAD", 0))
    real_vae = vae_loader.AutoencoderKLQwenImage

    def small_vae(**kwargs):
        kwargs["base_dim"] = 8
        return real_vae(**kwargs)

    stack.enter_context(patch.object(vae_loader, "AutoencoderKLQwenImage", small_vae))
    return {k: str(v) for k, v in files.items()}, tokenizers
