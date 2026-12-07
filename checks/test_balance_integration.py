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
