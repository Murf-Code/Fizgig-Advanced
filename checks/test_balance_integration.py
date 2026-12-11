"""CPU integration contracts for Balance Buckets."""
from types import SimpleNamespace
import random
import pytest
import torch

from fizgig.dataset.image_dataset import BucketBatchManager
from fizgig.dataset.config import ConfigSanitizer
from fizgig.families import form
from fizgig.families.loss_watch import Watch
from fizgig.training.epoch_order import layout
from test_save_stop import _losses, _run, data, tiny  # noqa: F401 - shared CPU trainer fixtures


def inventory():
    return {(64,64): [SimpleNamespace(item_key="a")],
            (64,96): [SimpleNamespace(item_key=k) for k in "bc"],
            (96,64): [SimpleNamespace(item_key=k) for k in "defghi"]}


def test_manager_schedule_and_resume():
    native = BucketBatchManager(inventory(), 4)
    assert len(native) == 4
    balanced = BucketBatchManager(inventory(), 4, balance_buckets=True)
    assert len(balanced) == 3
    group = lambda manager: SimpleNamespace(datasets=[SimpleNamespace(batch_manager=manager)])
    saved = layout(group(balanced))
    assert saved != layout(group(native))
    restored = BucketBatchManager(inventory(), 4, balance_buckets=True)
    assert saved == layout(group(restored))
    balanced.shuffle(random.Random(1), epoch=3, seed=42)
    restored.shuffle(random.Random(99), epoch=3, seed=42)
    def keys(m):
        return [(r,[i.item_key for i in b[s:s+4]],w) for r,b,s,w in m._balance_rows]
    assert keys(balanced) == keys(restored)
    assert all(len(k)==4 for _,k,_ in keys(balanced))
    assert sum(map(len, balanced.buckets.values())) == 9


def test_old_settings_and_modes():
    v = {"ENABLE_BUCKET": True, "SMART_BUCKETING": True}
    form.normalize_bucket_values(v)
    assert v == {"ENABLE_BUCKET": False, "SMART_BUCKETING": True, "BALANCE_BUCKETS": False}
    v = {"BALANCE_BUCKETS": True}
    form.normalize_bucket_values(v)
    assert v == {"ENABLE_BUCKET": False, "SMART_BUCKETING": False, "BALANCE_BUCKETS": True}
    with pytest.raises(ValueError):
        form.normalize_bucket_values({"BALANCE_BUCKETS": True, "SMART_BUCKETING": True})
    assert "balance_buckets" in ConfigSanitizer.DATASET_ASCENDABLE_SCHEMA


def test_exposure_weights_reach_backward_coefficients():
    watch = Watch.__new__(Watch)
    watch.watch = None
    p = torch.tensor([1., 3.], requires_grad=True)
    scaled, raw, kept, coeff = watch.weigh({"per": p}, ["a","b"], coefficients=True,
                                         exposure_weights=[.5, 1.5])
    scaled.backward()
    assert torch.allclose(p.grad, torch.tensor([.25,.75]))
    assert coeff == [.25,.75] and kept == [0,1] and raw.item() == 2


def test_native_cache_to_full_batches_and_epoch_replay(tmp_path):
    from PIL import Image
    from safetensors.torch import save_file
    from fizgig.dataset.image_dataset import ImageDataset
    from fizgig.training.epoch_order import generator_for_epoch

    photo = tmp_path / "photos"
    cache = tmp_path / "cache"
    photo.mkdir()
    cache.mkdir()
    for i, size in enumerate([(800,800)] * 3 + [(800,704)] * 2 + [(640,800)] * 4):
        p = photo / f"p{i:02}.png"
        Image.new("RGB", size).save(p)
        p.with_suffix(".txt").write_text("concept")

    def dataset(balance, epoch):
        ds = ImageDataset((992,992), ".txt", 4, 1, True, True,
                          image_directory=str(photo), cache_directory=str(cache),
                          architecture="anima", balance_buckets=balance)
        ds.set_seed(42, SimpleNamespace(value=epoch))
        return ds

    native = dataset(False, 1)
    geometry = {}
    for res, items in native.retrieve_latent_cache_batches(1):
        w, h = res
        for it in items:
            from pathlib import Path
            # Cache creation uses source paths; training uses cache filename stems.
            geometry[Path(it.item_key).stem] = res
            save_file({f"latent_{h//8}x{w//8}": torch.zeros(16,h//8,w//8)}, it.latent_cache_path)
            save_file({"cond__mock": torch.zeros(1,4)}, it.text_encoder_output_cache_path)
    native.prepare_for_training()
    assert native.num_train_items == 9
    before = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}

    def batches(epoch):
        ds = dataset(True, epoch)
        ds.prepare_for_training()
        assert ds.num_train_items == 9 and len(ds) == 3
        gen = torch.Generator()
        generator_for_epoch(gen, 42, epoch-1)
        order = torch.randperm(len(ds), generator=gen).tolist()
        result = []
        for i in order:
            b = ds[i]
            assert b["latents"].shape[0] == 4
            assert len(b["item_keys"]) == len(b["balance_weights"]) == 4
            assert len({geometry[k] for k in b["item_keys"]}) == 1
            result.append((b["item_keys"], b["balance_weights"]))
        return result

    first = batches(1)
    second = batches(2)
    assert first == batches(1) and second == batches(2)
    assert set(k for keys, _ in first+second for k in keys) == set(geometry)
    assert before == {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}


def test_launch_geometry_and_queue_roundtrip(tmp_path, monkeypatch):
    import toml
    from fizgig.families import launch
    from fizgig.families.registry import get
    from fizgig.web import queue

    keys = {"ENABLE_BUCKET": False, "SMART_BUCKETING": False, "BALANCE_BUCKETS": True}
    monkeypatch.setattr(queue, "QUEUE_FILE", str(tmp_path / "queue.json"))
    monkeypatch.setattr(queue, "_q", {"items": [], "held": False, "reason": "", "waiting": "",
                                      "timer": None, "for_pause": False, "failed": [], "batch": False})
    item = queue.add("krea2", keys, str(tmp_path), "balance", str(tmp_path))
    queue.load()
    assert queue.get(item["id"])["values"] == keys
    assert queue.update(item["id"], "krea2", keys, str(tmp_path), "balance", str(tmp_path))
    queue.load()
    saved = queue.get(item["id"])["values"]
    cfg = toml.loads(launch.dataset_toml(get("krea2"), {
        **saved, "enable_bucket": False, "no_upscale": True, "megapixels": 1,
        "BATCH_SIZE": "4", "image_folder": str(tmp_path)}))
    assert cfg["general"]["enable_bucket"] is True
    assert cfg["general"]["bucket_no_upscale"] is True
    assert cfg["general"]["balance_buckets"] is True
    assert not any("smart_bucket_plan" in d for d in cfg["datasets"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        launch.dataset_toml(get("krea2"), {**saved, "SMART_BUCKETING": True,
            "megapixels": 1, "image_folder": str(tmp_path)})


def test_281_image_batch_four_fragmented_inventory_resume():
    # Synthetic fragmentation matching the reported 281-image/137-step count;
    # this is not the user's exact dataset or its actual resolution geometry.
    buckets = {(496 + i*16, 496): [SimpleNamespace(item_key=f"{i}:{j}")
                for j in range(3 if i < 7 else 2)] for i in range(137)}
    standard = BucketBatchManager(buckets, 4)
    balanced = BucketBatchManager(buckets, 4, balance_buckets=True)
    assert sum(map(len, buckets.values())) == 281
    assert len(standard) == 137
    assert len(balanced) == 71
    def schedule(manager, epoch):
        manager.shuffle(random.Random(42), epoch=epoch, seed=42)
        return [(r, tuple(it.item_key for it in items[start:start+4]), tuple(weights))
                for r, items, start, weights in manager._balance_rows]
    first, second = schedule(balanced, 0), schedule(balanced, 1)
    restored = BucketBatchManager(buckets, 4, balance_buckets=True)
    assert first == schedule(restored, 0) and second == schedule(restored, 1)
    assert all(len(keys) == len(weights) == 4 for _, keys, weights in first+second)
    assert {key for _, keys, _ in first+second for key in keys} == {
        it.item_key for items in buckets.values() for it in items}
    assert sum(map(len, buckets.values())) == 281
    from fizgig.dataset.balance_buckets import exposure_budget
    budget = exposure_budget([len(items) for items in buckets.values()], 4, 10)
    uninterrupted = first + second + [row for epoch in range(2, 10) for row in schedule(balanced, epoch)]
    resumed = BucketBatchManager(buckets, 4, balance_buckets=True)
    tail = [row for epoch in range(4, 10) for row in schedule(resumed, epoch)]
    assert len(uninterrupted) == budget.total_batches == 710
    assert budget.extra_slots == 30
    assert tail == uninterrupted[4 * budget.batches_per_logical_epoch:]


def test_train_and_resume_with_rounded_logical_epochs(tiny, tmp_path):
    import json
    from pathlib import Path
    from safetensors.torch import load_file

    trainer, cached_config = tiny
    config = tmp_path / "balance.toml"
    config.write_text(Path(cached_config).read_text().replace(
        "batch_size = 2", "batch_size = 3\nbalance_buckets = true"))
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert _run(trainer, str(config), full) == "done"
    assert _run(trainer, str(config), resumed, press_at=5) == "stopped"
    restore = resumed / "t-000002-state"
    meta = json.loads((restore / "training_state.json").read_text())
    assert meta["balance_bucket_mode"] and meta["balance_bucket_layout"]
    assert meta["mid_epoch"]["steps_per_epoch"] == 3
    assert meta["global_step"] == 5
    (resumed / ".pause_requested").unlink()
    assert _run(trainer, str(config), resumed, resume=str(restore)) == "done"
    assert [row["s"] for row in _losses(resumed)] == list(range(1, 10))
    assert _losses(resumed) == _losses(full)
    weights = load_file(str(full / "t.safetensors"))
    restored = load_file(str(resumed / "t.safetensors"))
    assert weights.keys() == restored.keys()
    assert all(torch.equal(weights[k], restored[k]) for k in weights)
