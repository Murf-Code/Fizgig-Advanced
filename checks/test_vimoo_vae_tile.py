"""Vimoo's full-first OOM fallback, using a real, small Wan decoder on CPU."""
import weakref

import pytest
import torch
import torch.nn.functional as F

from fizgig.vimoo import vae, vae_tiles as tiles


@pytest.fixture
def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = vae.WanVAE_(dim=16, dec_dim=32, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=1,
                           attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0)
        return model.eval().requires_grad_(False)


def test_tile_layout_covers_aligned_dimensions():
    for length in range(16, 1025, 16):
        starts, lengths, overlaps = tiles._split_tiles(length)
        assert starts[0] == 0 and starts[-1] + lengths[-1] == length
        assert all(x % tiles.RATIO == 0 for x in starts + lengths + overlaps)
        assert all(0 < ov < min(a, b) for ov, a, b in zip(overlaps, lengths, lengths[1:]))
        for start, previous, width, overlap in zip(starts[1:], starts, lengths, overlaps):
            assert start == previous + width - overlap


def test_a_single_tile_is_exactly_the_full_decode(tiny):
    z = torch.zeros(1, 48, 2, 2, 3)
    full = vae.decode(tiny, z)
    with torch.no_grad():
        single = tiles._tiled_decode(tiny, z, vae._scale(z.device, z.dtype)).float().clamp_(-1, 1)
    assert full.shape == (1, 3, 5, 32, 48)
    assert torch.equal(full, single)


def test_real_multitile_decode_retries_after_failed_buffers_are_released(tiny, monkeypatch):
    monkeypatch.setattr(tiles, "_TILE_PX", 128)
    monkeypatch.setattr(tiles, "_TILE_OVERLAP", 32)
    generator = torch.Generator().manual_seed(1)
    z = torch.randn(1, 48, 2, 10, 12, generator=generator)
    full = vae.decode(tiny, z)
    calls, references = [], []
    actual = tiny.decode

    def fails_first(z, scale):
        calls.append(z.shape[-2:])
        if len(calls) == 1:
            temp = torch.empty(17)
            cached = torch.empty(23)
            references.extend((weakref.ref(temp), weakref.ref(cached)))
            tiny._feat_map[0] = cached
            raise torch.OutOfMemoryError("simulated full-decode OOM")
        assert all(ref() is None for ref in references)
        return actual(z, scale)

    monkeypatch.setattr(tiny, "decode", fails_first)
    out = vae.decode(tiny, z)
    assert calls == [(10, 12)] + [(8, 8)] * 4
    assert out.shape == full.shape == (1, 3, 5, 160, 192)
    assert out.dtype == torch.float32 and out.isfinite().all()
    assert F.cosine_similarity(out.flatten(), full.flatten(), dim=0).item() > .9
    monkeypatch.setattr(tiny, "decode", actual)
    with torch.no_grad():
        expected = tiles._tiled_decode(tiny, z, vae._scale(z.device, z.dtype)).float().clamp_(-1, 1)
    assert torch.equal(out, expected)


def test_rectangular_clip_with_one_short_axis(monkeypatch):
    monkeypatch.setattr(tiles, "_TILE_PX", 64)
    monkeypatch.setattr(tiles, "_TILE_OVERLAP", 16)

    class LocalDecode(torch.nn.Module):
        def decode(self, z, scale):
            return z.repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1)

    x = torch.linspace(0, 1, 24).reshape(1, 1, 1, 2, 12)
    model = LocalDecode()
    for z in (x, x.transpose(-2, -1)):
        assert torch.allclose(tiles._tiled_decode(model, z, None), model.decode(z, None))


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, RuntimeError])
def test_small_oom_and_unrelated_errors_propagate_without_retry(tiny, monkeypatch, error):
    calls = []

    def fail(z, scale):
        calls.append(z.shape[-2:])
        raise error("simulated CUDA out of memory text")

    monkeypatch.setattr(tiny, "decode", fail)
    # Even an OOM-looking message does not trigger a retry unless it has the actual PyTorch type.
    shape = (2, 3) if error is torch.OutOfMemoryError else (2, 17)
    with pytest.raises(error, match="simulated CUDA out of memory text"):
        vae.decode(tiny, torch.zeros(1, 48, 1, *shape))
    assert calls == [shape]


def test_tiled_oom_surfaces_and_releases_cached_features(tiny, monkeypatch):
    monkeypatch.setattr(tiles, "_TILE_PX", 64)
    monkeypatch.setattr(tiles, "_TILE_OVERLAP", 16)
    tiny.clear_cache()
    calls = []

    def fail(z, scale):
        calls.append(z.shape[-1])
        tiny._feat_map[0] = torch.empty(3)
        raise torch.OutOfMemoryError("full" if len(calls) == 1 else "tile")

    monkeypatch.setattr(tiny, "decode", fail)
    with pytest.raises(torch.OutOfMemoryError, match="tile"):
        vae.decode(tiny, torch.zeros(1, 48, 1, 2, 5))
    assert calls == [5, 4]
    assert all(item is None for item in tiny._feat_map)


def test_output_conversion_oom_releases_full_output_and_retries(tiny, monkeypatch):
    import weakref
    monkeypatch.setattr(tiles, "_TILE_PX", 64)
    monkeypatch.setattr(tiles, "_TILE_OVERLAP", 16)
    calls, failed = [], []
    class FailedConversion:
        def float(self):
            raise torch.OutOfMemoryError("output cast")
    def decode(z, scale):
        calls.append(z.shape[-2:])
        if len(calls) == 1:
            out = FailedConversion()
            failed.append(weakref.ref(out))
            return out
        assert failed[0]() is None
        return torch.zeros(*z.shape[:1], 3, z.shape[2], *(n * 16 for n in z.shape[-2:]))
    monkeypatch.setattr(tiny, "decode", decode)
    out = vae.decode(tiny, torch.zeros(1, 48, 1, 2, 5))
    assert calls[0] == (2, 5) and len(calls) > 1
    assert out.shape == (1, 3, 1, 32, 80) and torch.count_nonzero(out) == 0


def test_cpu_stitched_bfloat16_tiles_preserve_original_blending(tiny, monkeypatch):
    monkeypatch.setattr(tiles, "_TILE_PX", 64)
    monkeypatch.setattr(tiles, "_TILE_OVERLAP", 16)
    def decode(z, scale):
        frame = z[:, :3].float().repeat_interleave(16, -2).repeat_interleave(16, -1)
        return frame.to(torch.bfloat16)
    monkeypatch.setattr(tiny, "decode", decode)
    z = torch.randn(1, 48, 2, 5, 7)
    expected = tiles._tiled_decode(tiny, z, None).float()
    out = tiles._tiled_decode(tiny, z, None, output_device="cpu", output_dtype=torch.float32)
    assert out.dtype == torch.float32 and out.device.type == "cpu"
    assert torch.equal(expected, out)


def test_driver_requests_host_frames_without_changing_preview_contract(tiny, monkeypatch):
    from fizgig.families.registry import get
    driver = get("vimoo").load_driver()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def decoded(_vae, z, *, output_device):
        assert output_device == "cpu"
        return torch.zeros(1, 3, z.shape[2], 16, 32)
    monkeypatch.setattr(vae, "decode", decoded)
    result = driver.decode(tiny, torch.zeros(1, 48, 3, 1, 2), 32, 16)
    assert result["frames"].shape == (3, 3, 16, 32)
    assert result["image"].size == (32, 16) and result["frames"].mean() == 0.5
    assert driver.decode(tiny, torch.zeros(1, 48, 1, 1, 2), 32, 16).size == (32, 16)
