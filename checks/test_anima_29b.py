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


def test_official_turbo_preserves_base_and_29b_preview_choices():
    small, big = get("anima"), get("anima_29b")
    model, sampling = small.preview_checkpoint()
    assert model.path.endswith("anima-turbo-v1.2.safetensors")
    assert model.alt_path.endswith("anima-turbo-v1.2b.safetensors")
    assert not model.required and not model.bulk_fetch
    assert sampling.steps == 10 and sampling.cfg == 1
    assert small.train_preview_checkpoint and not small.preview_checkpoint_on
    assert small.preview_speed() is not None
    assert big.preview_checkpoint() is None and big.preview_speed() is None


def test_turbo_preview_parks_stream_without_moving_cpu_masters(monkeypatch):
    from types import SimpleNamespace
    from fizgig.families import quant
    from fizgig.training.frozen_block_stream import FrozenBlockStream
    driver = get("anima").load_driver()
    stream = FrozenBlockStream.__new__(FrozenBlockStream)
    moves = []
    stream.place = lambda device: moves.append(str(device))
    model = SimpleNamespace(_frozen_block_stream=stream)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    def forbid(*args):
        raise AssertionError("streamed weights must not move via quant.move")
    monkeypatch.setattr(quant, "move", forbid)
    token = driver.park_for_preview(model, "cuda")
    assert token is stream and moves == ["cpu"]
    driver.unpark_after_preview(model, "cuda", token)
    assert moves == ["cpu", "cuda"]


@pytest.mark.parametrize("free,force,expected", [(12, False, "bf16"), (5, False, "int8"), (12, True, "int8")])
def test_turbo_preview_precision_is_independent_of_training(monkeypatch, free, force, expected):
    from fizgig.families import quant
    driver = get("anima").load_driver()
    monkeypatch.setattr(driver, "dit_gb", lambda path: 4.18)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(quant, "free_vram_gb", lambda: free)
    calls = []
    model = torch.nn.Linear(2, 2)
    def load(drv, path, device, precision, swap, supports_backward):
        calls.append((drv, path, device, precision, swap, supports_backward))
        return model, 0
    monkeypatch.setattr(quant, "load_base", load)
    actual, swapped = driver.load_preview_checkpoint("turbo.safetensors", "cuda", int8=force)
    assert actual is model and swapped == 0 and not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert calls == [(driver, "turbo.safetensors", "cuda", expected, 0, False)]
