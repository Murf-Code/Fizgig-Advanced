"""CPU regressions for frozen Smart Bucketing geometry."""
import json
from pathlib import Path

import pytest
from PIL import Image

from fizgig.dataset.image_dataset import BucketSelector, ImageDataset
from fizgig.dataset import smart_bucketing as sb


def pictures(tmp_path):
    paths = []
    for i, size in enumerate([(800, 800)] * 8 + [(800, 704), (816, 704), (832, 704), (848, 720)]):
        path = tmp_path / f"p{i:02}.png"
        Image.new("RGB", size).save(path)
        path.with_suffix(".txt").write_text("concept")
        paths.append(str(path))
    return paths


def test_frozen_plan_and_inventory(tmp_path):
    paths = pictures(tmp_path)
    selector = BucketSelector((992, 992), True, True, 16)
    p = sb.make_plan(paths, selector, 4)
    assert p == sb.make_plan(list(reversed(paths)), selector, 4)
    before, after = sb.report(p)
    assert (before["steps"], after["steps"]) == (6, 3)
    assert after["items"] == 12
    assert after["min_area_retained"] >= sb.MIN_AREA
    assert after["min_relative_crop_retained"] >= sb.MIN_CROP
    assert all(p["items"][f"p{i:02}"][1] == p["items"][f"p{i:02}"][2] for i in range(8))
    raw = sb.pack(p)
    assert sb.decode(raw, batch=4, repeats=1, selector=selector) == p
    sb.validate_inventory(p, paths)
    with pytest.raises(ValueError, match="inventory"):
        sb.validate_inventory(p, paths[:-1])
    with pytest.raises(ValueError, match="settings"):
        sb.decode(raw, batch=2, repeats=1, selector=selector)
    with pytest.raises(ValueError, match="frozen"):
        sb.resolution(p, "p08", (100, 100))
    cfg = {"datasets": [{"smart_bucket_plan": raw, "image_directory": str(tmp_path)}]}
    sig = sb.signature(cfg)
    assert sig == sb.signature({"datasets": [{"smart_bucket_plan": raw, "image_directory": "moved"}]})
    sb.require_resume(sig, sig)
    with pytest.raises(ValueError, match="checkpoint layout"):
        sb.require_resume(sig, None)


def test_repeats_never_increase_steps(tmp_path):
    paths = pictures(tmp_path)
    selector = BucketSelector((992, 992), True, True, 16)
    for batch in (2, 4, 8):
        for repeats in (1, 2, 3):
            p = sb.make_plan(paths, selector, batch, repeats)
            before, after = sb.report(p)
            assert after["items"] == len(paths) * repeats
            assert after["steps"] <= before["steps"]


def test_actual_cache_geometry_and_holdout(tmp_path):
    import torch
    from safetensors.torch import save_file
    paths = pictures(tmp_path)
    selector = BucketSelector((992, 992), True, True, 16)
    p = sb.make_plan(paths, selector, 4)
    cache = tmp_path / "cache"
    cache.mkdir()
    ds = ImageDataset((992, 992), ".txt", 4, 1, True, True,
                      image_directory=str(tmp_path), cache_directory=str(cache),
                      architecture="anima", smart_bucket_plan=sb.pack(p))
    actual = {}
    for res, items in ds.retrieve_latent_cache_batches(1):
        for it in items:
            key = sb.stem(it.item_key)
            actual[key] = tuple(res)
            assert actual[key] == tuple(p["items"][key][2])
            w, h = res
            save_file({f"latent_{h//8}x{w//8}": torch.zeros(16,h//8,w//8)}, it.latent_cache_path)
            save_file({"cond__mock": torch.zeros(1, 4)}, it.text_encoder_output_cache_path)
    assert len(actual) == len(paths)
    ds.prepare_for_training()
    assert len(ds) == sb.report(p)[1]["steps"]
    assert ds.num_train_items == len(paths)
    # A missing optimized latent must not silently drop a training image.
    # A transposed tensor is not compatible even when both dimensions are present.
    key = "p08"
    w, h = actual[key]
    latent = next(cache.glob(f"{key}_*_anima.safetensors"))
    save_file({f"latent_{w//8}x{h//8}": torch.zeros(16,w//8,h//8)}, str(latent))
    assert not ImageDataset.latent_cache_matches_reso(str(latent), (w,h), "anima", strict_still=True)
    latent.unlink()
    with pytest.raises(ValueError, match="lack compatible caches"):
        ds.prepare_for_training()
