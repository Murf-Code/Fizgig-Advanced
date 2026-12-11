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


def test_actual_cache_geometry(tmp_path):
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


def test_preflight_and_holdout_use_one_saved_plan(tmp_path):
    from types import SimpleNamespace
    import os
    import toml
    import torch
    from safetensors.torch import save_file
    from fizgig.dataset.image_dataset import source_stamp
    from fizgig.families.cache import vae_stamp, encoder_stamp
    from fizgig.families.cache_preflight import scan
    from fizgig.training.holdout import HOLDOUT_CACHE, content
    folder = tmp_path / "photos"
    folder.mkdir()
    paths = pictures(folder)
    cache = tmp_path / "cache"
    cache.mkdir()
    held = [paths[0]]
    hfile = tmp_path / "holdout.json"
    hfile.write_text(content(held))
    held_cache = cache / HOLDOUT_CACHE
    held_cache.mkdir()
    vae, te = tmp_path / "vae", tmp_path / "te"
    vae.write_bytes(b"vae")
    te.write_bytes(b"te")
    desc = SimpleNamespace(arch_id="anima", bucket_step=16, media=("photo",))
    native = toml.dumps({"general": {"resolution": [992,992], "batch_size": 4,
        "num_repeats": 1, "enable_bucket": True, "bucket_no_upscale": True,
        "caption_extension": ".txt", "holdout_file": str(hfile)},
        "datasets": [{"image_directory": str(folder), "cache_directory": str(cache)}]})
    text, log = sb.prepare_toml(native, desc, held)
    config = toml.loads(text)
    plans = sb.snapshot(config)
    p = plans[0][1]
    assert "p00" not in p["items"]
    assert "utilization" in log[0]
    restored, _ = sb.prepare_toml(native, desc, held, saved_plans=plans)
    assert sb.signature(toml.loads(restored)) == sb.signature(config)
    selector = BucketSelector((992,992), True, True, 16)
    ds = ImageDataset((992,992), ".txt", 4, 1, True, True,
        image_directory=str(folder), cache_directory=str(cache), architecture="anima",
        holdout_file=str(hfile), holdout_only=True, smart_bucket_plan=sb.pack(p))
    assert ds.smart_bucket_plan is None
    assert ds.datasource.image_paths == held
    changed = 0
    def write_latent(path, dest):
        source_w, source_h = sb.header(path)
        w,h = dest
        cd = held_cache if path in held else cache
        save_file({f"latent_{h//8}x{w//8}": torch.zeros(16,h//8,w//8)},
            str(cd / f"{sb.stem(path)}_{source_w:04}x{source_h:04}_anima.safetensors"),
            metadata={"architecture": "anima", "source": source_stamp(path),
                      "source_mtime_ns": str(os.stat(path).st_mtime_ns), "vae_encoder": vae_stamp(str(vae))})
    for path in paths:
        b = selector.get_bucket_resolution(sb.header(path))
        d = tuple(p["items"][sb.stem(path)][2]) if path not in held else b
        changed += b != d
        write_latent(path, b)
        cd = held_cache if path in held else cache
        save_file({"cond__mock": torch.zeros(1,4)}, str(cd / f"{sb.stem(path)}_anima_te.safetensors"),
            metadata={"architecture": "anima", "caption1": "concept", "text_encoder": encoder_stamp(str(te))})
    assert changed > 0
    assert scan(desc, text, held_paths=held, vae_model=str(vae), text_model=str(te)) == {
        "checked": 12, "latents": changed, "text": 0}
    for path in paths:
        if path not in held:
            write_latent(path, tuple(p["items"][sb.stem(path)][2]))
    assert scan(desc, text, held_paths=held, vae_model=str(vae), text_model=str(te)) == {
        "checked": 12, "latents": 0, "text": 0}


def test_nondivisible_repeats_can_merge_source_tails():
    # Three sources in each of two compatible buckets have nine repeated
    # occurrences per bucket; combining their one-occurrence tails saves a step.
    rows = [((800,800),(800,800))]*3 + [((800,784),(800,784))]*3
    assigned = sb.repeat_hybrid(rows,4,3,sb.MIN_AREA,sb.MIN_CROP)
    before = sb.batches([b for _,b in rows for _ in range(3)],4)
    after = sb.batches([d for d in assigned for _ in range(3)],4)
    assert before == 6 and after == 5
    assert all(sb.acceptable(*row,d,sb.MIN_AREA,sb.MIN_CROP) for row,d in zip(rows,assigned))


def test_repeat_hybrid_never_increases_physical_batches():
    import random
    rng = random.Random(42)
    for batch,repeats in [(4,3),(5,2),(4,7),(8,3),(8,5)]:
        for _ in range(10):
            rows = [((w,h),(w,h)) for w,h in
                    [(rng.choice(range(704,801,16)),rng.choice(range(704,801,16))) for _ in range(30)]]
            assigned = sb.repeat_hybrid(rows,batch,repeats,sb.MIN_AREA,sb.MIN_CROP)
            before = sb.batches([b for _,b in rows for _ in range(repeats)],batch)
            after = sb.batches([d for d in assigned for _ in range(repeats)],batch)
            assert after <= before
            assert all(sb.acceptable(*row,d,sb.MIN_AREA,sb.MIN_CROP) for row,d in zip(rows,assigned))
