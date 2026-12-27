"""A memory-mapped Qwen encoder can serve new prompts while the DiT stays resident."""
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from fizgig.families.macos import place_text_encoder


@pytest.mark.parametrize("vision_language", (False, True), ids=("qwen3", "qwen3_vl"))
@torch.no_grad()
def test_text_encoder_memory_pressure(tmp_path, vision_language):
    from accelerate import cpu_offload
    from transformers import Qwen3Config, Qwen3Model, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = dict(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, intermediate_size=128,
                  num_hidden_layers=2, vocab_size=80, head_dim=32)
    if vision_language:
        config["rope_scaling"] = {"rope_type": "default", "mrope_section": [8, 4, 4], "mrope_interleaved": True}
        vision = dict(depth=1, hidden_size=64, num_heads=2, intermediate_size=128, out_hidden_size=64,
                      deepstack_visual_indexes=[])
        model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(text_config=config, vision_config=vision))
        model.model.visual = model.lm_head = None
    else:
        model = Qwen3Model(Qwen3Config(**config))
    path = tmp_path / "tiny.safetensors"
    save_file(model.bfloat16().state_dict(), path)
    model.load_state_dict(load_file(path), assign=True)
    model.eval().requires_grad_(False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ids = torch.tensor([[2, 3, 4, 5], [0, 0, 4, 6]])
    mask = ids.ne(0).long()

    def encode(module, dev, *, explicit=False):
        params = dict(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        if vision_language:
            module = module.model
            if explicit:
                pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
                params["position_ids"] = pos[None].expand(4, -1, -1).to(dev)
        return module(**params).last_hidden_state.cpu()[mask.bool()]

    expected = encode(model, "cpu")
    with patch.object(torch.mps, "empty_cache"), patch.object(torch.mps, "recommended_max_memory", return_value=4096), \
            patch.object(torch.mps, "driver_allocated_memory", return_value=2048), \
            patch("accelerate.cpu_offload", side_effect=lambda m, execution_device: cpu_offload(m, device)) as offload:
        streamed = place_text_encoder(model, torch.device("mps"))
        offload.assert_called_once_with(model, execution_device=torch.device("mps"))
    for _ in range(2):
        torch.testing.assert_close(encode(streamed, device, explicit=True), expected, rtol=.03, atol=.03)
        assert all(p.is_meta for p in streamed.parameters())
