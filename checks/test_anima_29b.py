"""Anima 2.9B architecture and header checks (adapted from upstream Fizgig #410)."""
import pytest
import torch
from safetensors.torch import save_file

from fizgig.anima.driver import block_count
from fizgig.families.registry import family_of_lora, get


def test_contiguous_checkpoint_block_counts():
    assert block_count([f"net.blocks.{i}.mlp.layer1.weight" for i in range(40)]) == 40
    assert block_count([f"blocks.{i}.self_attn.q_proj.weight" for i in range(28)]) == 28
    assert block_count(["llm_adapter.x"]) == 0
    with pytest.raises(RuntimeError, match="missing transformer blocks"):
        block_count(["blocks.0.weight", "blocks.2.weight"])


@pytest.mark.parametrize("key,n,other", [("anima", 40, "Anima 2.9B"), ("anima_29b", 28, "Anima")])
def test_wrong_checkpoint_rejected_before_loading(tmp_path, monkeypatch, key, n, other):
    import safetensors.torch
    p = tmp_path / "dit.safetensors"
    save_file({f"net.blocks.{i}.mlp.layer2.weight": torch.zeros(1) for i in range(n)}, str(p))
    def forbid(*args, **kwargs):
        raise AssertionError("wrong checkpoint must be rejected before tensor allocation")
    monkeypatch.setattr(safetensors.torch, "load_file", forbid)
    with pytest.raises(RuntimeError, match=f"pick {other} on the Training tab"):
        get(key).load_driver().load_dit(str(p), "cpu")


@pytest.mark.parametrize("n,key", [(28, "anima"), (40, "anima_29b")])
def test_lora_family_from_header(tmp_path, n, key):
    p = tmp_path / "lora.safetensors"
    sd = {}
    for i in range(n):
        for m in ("self_attn_q_proj", "mlp_layer1"):
            sd[f"lora_unet_blocks_{i}_{m}.lora_down.weight"] = torch.zeros(2, 4)
            sd[f"lora_unet_blocks_{i}_{m}.lora_up.weight"] = torch.zeros(4, 2)
    save_file(sd, str(p))
    assert family_of_lora(str(p)).key == key


def test_description_and_swap_limits():
    small, big = get("anima"), get("anima_29b")
    assert small.n_blocks == 28 and big.n_blocks == 40
    assert big.arch_id != small.arch_id
    assert big.load_driver().max_blocks_to_swap() == big.swap_capacity == 38
    assert not big.swap_auto_qualified
    assert big.streams_blocks("bf16") and big.streams_blocks("int8")
    assert not big.streams_blocks("nf4")
    assert big.preview_checkpoint() is None and big.preview_speed() is None
    assert [m.same_as for m in big.model_files if m.role in ("vae", "text_encoder")] == ["anima_vae", "anima_text_encoder"]
    assert big.load_driver().block_of("blocks.39.mlp.layer1") == "block_39"
    assert small.load_driver().block_of("blocks.39.mlp.layer1") is None
