"""Versioned epoch ordering, independent of model/preview global RNG."""
import hashlib
import json
import torch

VERSION = 1

def layout(group):
    rows = []
    for ds in group.datasets:
        bm = ds.batch_manager
        rows.append([bm.batch_size, [[list(r), [str(it.item_key) for it in bm.buckets[r]]]
                                     for r in bm.bucket_resos],
                     getattr(bm, "quota_mode", None), list(bm.bucket_batch_indices)])
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

def epoch_seed(seed, epoch):
    return int.from_bytes(hashlib.sha256(f"fizgig-epoch-v1:{seed}:{epoch}".encode()).digest()[:8], "little")

def generator_for_epoch(generator, seed, epoch):
    generator.manual_seed(epoch_seed(seed, epoch))

def contract(group, seed):
    return {"version": VERSION, "seed": int(seed), "layout": layout(group),
            "dataset_seeds": [ds.seed for ds in group.datasets]}

def check_prefix(batch_key, cursor, saved):
    if cursor >= len(saved):
        return False
    if list(batch_key) != list(saved[cursor][0]):
        raise RuntimeError("[resume] saved epoch batch prefix differs; restore original dataset or use epoch-boundary checkpoint")
    return True
