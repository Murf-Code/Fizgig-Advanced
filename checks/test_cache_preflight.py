"""Cache preflight: skip clean stages and repair only stale cache classes."""
import os
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from fizgig.dataset.image_dataset import source_stamp
from fizgig.families.cache import encoder_stamp, vae_stamp
from fizgig.families.cache_preflight import scan


@pytest.fixture
def cached_still(tmp_path):
    img = tmp_path / "photos"
    cache = tmp_path / "cache"
    img.mkdir()
    cache.mkdir()
    picture = img / "one.png"
    Image.new("RGB", (64, 64), "navy").save(picture)
    caption = img / "one.txt"
    caption.write_text("lion, blue mane", encoding="utf8")
    vae = tmp_path / "vae.bin"
    text = tmp_path / "text.bin"
    vae.write_bytes(b"vae version 1")
    text.write_bytes(b"text version 1")
    desc = SimpleNamespace(media=("photo",), arch_id="krea2drv", bucket_step=16)
    config = (f'[general]\nresolution = [64, 64]\ncaption_extension = ".txt"\n'
              f'enable_bucket = true\nbucket_no_upscale = true\n'
              f'[[datasets]]\nimage_directory = "{img.as_posix()}"\n'
              f'cache_directory = "{cache.as_posix()}"\n')
    latent = cache / "one_0064x0064_krea2drv.safetensors"
    txtcache = cache / "one_krea2drv_te.safetensors"

    def save():
        save_file({"latent_8x8": torch.zeros(2, 8, 8)}, str(latent),
                  metadata={"architecture": "krea2drv", "source": source_stamp(str(picture)),
                            "source_mtime_ns": str(os.stat(picture).st_mtime_ns),
                            "vae_encoder": vae_stamp(str(vae), strict=True)})
        save_file({"cond__hidden_states": torch.ones(1, 1)}, str(txtcache),
                  metadata={"architecture": "krea2drv", "caption1": caption.read_text(),
                            "text_encoder": encoder_stamp(str(text), strict=True)})

    save()

    def inspect(cfg=None, held=None, execution="bf16"):
        return scan(desc, cfg or config, held_paths=held, vae_model=str(vae), text_model=str(text),
                    execution_precision=execution)

    return SimpleNamespace(image=picture, caption=caption, latent=latent, txtcache=txtcache,
                           cache=cache, vae=vae, text=text, config=config, inspect=inspect, save=save)


def test_complete_cache_requires_no_encoding(cached_still):
    assert cached_still.inspect() == {"checked": 1, "latents": 0, "text": 0}


def test_caption_change_only_invalidates_text(cached_still):
    cached_still.caption.write_text("lion, indigo mane", encoding="utf8")
    assert cached_still.inspect() == {"checked": 1, "latents": 0, "text": 1}


def test_image_edit_only_invalidates_latents(cached_still):
    s = os.stat(cached_still.image)
    os.utime(cached_still.image, ns=(s.st_atime_ns, s.st_mtime_ns + 2_000_000_000))
    assert cached_still.inspect() == {"checked": 1, "latents": 1, "text": 0}


def test_same_second_image_edit_invalidates_new_latent_cache(cached_still):
    before = os.stat(cached_still.image)
    old_stamp = source_stamp(str(cached_still.image))
    ns = before.st_mtime_ns + (1 if before.st_mtime_ns % 1_000_000_000 < 999_999_999 else -1)
    os.utime(cached_still.image, ns=(before.st_atime_ns, ns))
    assert source_stamp(str(cached_still.image)) == old_stamp  # the legacy stamp misses this
    assert cached_still.inspect() == {"checked": 1, "latents": 1, "text": 0}


def test_missing_cache_and_corrupt_header_are_detected(cached_still):
    cached_still.latent.unlink()
    assert cached_still.inspect()["latents"] == 1
    cached_still.save()
    cached_still.txtcache.write_bytes(b"not safetensors")
    assert cached_still.inspect()["text"] == 1


def test_changed_resolution_only_invalidates_latents(cached_still):
    # A larger target with upscaling requires different latent geometry.
    changed = cached_still.config.replace("resolution = [64, 64]", "resolution = [128, 128]")
    changed = changed.replace("bucket_no_upscale = true", "bucket_no_upscale = false")
    assert cached_still.inspect(changed) == {"checked": 1, "latents": 1, "text": 0}


def test_different_vae_invalidates_provenanced_latents(cached_still):
    cached_still.vae.write_bytes(b"vae version 2 is different")
    assert cached_still.inspect() == {"checked": 1, "latents": 1, "text": 0}


def test_different_text_encoder_invalidates_cached_caption(cached_still):
    cached_still.text.write_bytes(b"text version 2 is different")
    assert cached_still.inspect() == {"checked": 1, "latents": 0, "text": 1}


def test_holdout_cache_is_checked_in_its_separate_directory(cached_still):
    from fizgig.training.holdout import HOLDOUT_CACHE

    held_dir = cached_still.cache / HOLDOUT_CACHE
    held_dir.mkdir()
    cached_still.latent.replace(held_dir / cached_still.latent.name)
    cached_still.txtcache.replace(held_dir / cached_still.txtcache.name)
    assert cached_still.inspect(held=[str(cached_still.image)]) == {
        "checked": 1, "latents": 0, "text": 0
    }


def test_an_unhandled_caption_transform_runs_the_standard_stage(cached_still):
    transformed = cached_still.config.replace(
        'caption_extension = ".txt"', 'caption_extension = ".txt"\ntag_shuffle = true'
    )
    assert cached_still.inspect(transformed) is None


def test_removed_picture_caches_are_flagged_for_cleanup(cached_still):
    orphan = cached_still.cache / "deleted_0064x0064_krea2drv.safetensors"
    orphan.write_bytes(b"old")
    assert cached_still.inspect()["latents"] == 1


def test_missing_model_file_never_skips_expensive_stage(cached_still):
    cached_still.vae.unlink()
    assert cached_still.inspect() is None


def test_strict_encoder_fingerprint_rejects_same_size_replacement(tmp_path):
    from fizgig.families.cache import _cached_matches
    from safetensors.torch import save_file
    import torch
    model = tmp_path / "encoder.safetensors"
    model.write_bytes(b"aaaa")
    old = encoder_stamp(str(model), strict=True)
    path = str(tmp_path / "caption.safetensors")
    save_file({"cond__test": torch.ones(1)}, path, metadata={"caption1": "caption", "text_encoder": old})
    assert _cached_matches(path, "caption", "", old)
    model.write_bytes(b"bbbb")
    new = encoder_stamp(str(model), strict=True)
    assert old != new
    assert not _cached_matches(path, "caption", "", new)
    save_file({"cond__test": torch.ones(1)}, path, metadata={"caption1": "caption"})
    assert not _cached_matches(path, "caption", "", new)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_krea2_cache_preserves_existing_file(tmp_path, bad):
    from types import SimpleNamespace
    from fizgig.families.cache import save_cond
    model = tmp_path / "encoder.safetensors"
    model.write_bytes(b"encoder")
    stamp = encoder_stamp(str(model), strict=True)
    desc = SimpleNamespace(arch_id="krea2drv", text_cache_trim=False)
    path = tmp_path / "item_krea2drv_te.safetensors"
    item = SimpleNamespace(text_encoder_output_cache_path=str(path), caption="caption", item_key="item")
    save_cond(desc, item, {"hidden_states": torch.ones(2, 3)}, encoder=stamp)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Nonfinite"):
        save_cond(desc, item, {"hidden_states": torch.full((2, 3), bad)}, encoder=stamp)
    assert path.read_bytes() == before


def test_vae_same_size_and_mtime_replacement(cached_still):
    st = cached_still.vae.stat()
    cached_still.vae.write_bytes(b"vae version 2")
    os.utime(cached_still.vae, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert cached_still.inspect() == {"checked": 1, "latents": 1, "text": 0}


def test_precision_preflight_and_resume_never_cross_reuse(cached_still):
    import shutil
    from fizgig.families.launch import uncached_pictures
    assert cached_still.inspect(execution="bf16") == {"checked": 1, "latents": 0, "text": 0}
    assert cached_still.inspect(execution="fp16") == {"checked": 1, "latents": 1, "text": 1}
    assert uncached_pictures(cached_still.config, execution_precision="bf16") == 0
    assert uncached_pictures(cached_still.config, execution_precision="fp16") == 1
    fp16 = cached_still.cache / "_fizgig_fp16_v1"
    fp16.mkdir()
    # Synthetic valid headers exercise the namespace, not actual encoding parity.
    for p in (cached_still.latent, cached_still.txtcache):
        shutil.copyfile(p, fp16 / p.name)
    assert cached_still.inspect(execution="fp16") == {"checked": 1, "latents": 0, "text": 0}
    assert uncached_pictures(cached_still.config, execution_precision="fp16") == 0
    cached_still.latent.unlink()
    assert cached_still.inspect(execution="bf16")["latents"] == 1
    assert cached_still.inspect(execution="fp16")["latents"] == 0


def test_fp16_holdout_preflight_uses_nested_precision_namespace(cached_still):
    import shutil
    from fizgig.training.holdout import HOLDOUT_CACHE
    from fizgig.families.launch import uncached_pictures
    held = [str(cached_still.image)]
    fp16_held = cached_still.cache / "_fizgig_fp16_v1" / HOLDOUT_CACHE
    fp16_held.mkdir(parents=True)
    for p in (cached_still.latent, cached_still.txtcache):
        shutil.copyfile(p, fp16_held / p.name)
    assert cached_still.inspect(held=held, execution="fp16") == {"checked": 1, "latents": 0, "text": 0}
    # Missing BF16 hold-out entries plus orphaned ordinary BF16 entries.
    assert cached_still.inspect(held=held, execution="bf16") == {"checked": 1, "latents": 2, "text": 2}
    assert uncached_pictures(cached_still.config, held_paths=held, execution_precision="fp16") == 0
