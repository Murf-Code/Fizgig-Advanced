"""Versioned epoch ordering, independent of model/preview global RNG."""
import hashlib
import json
import torch

VERSION = 1

def layout(group):
    rows = []
    for ds in group.datasets:
        bm = ds.batch_manager
        row = [bm.batch_size, [[list(r), [str(it.item_key) for it in bm.buckets[r]]]
                              for r in bm.bucket_resos],
               getattr(bm, "quota_mode", None), list(bm.bucket_batch_indices)]
        if getattr(bm, "balance_buckets", False):
            row.append("balance-v1")
        rows.append(row)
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


def staged_contract(main_contract, low_group, seed, *, until, blend, epochs):
    """Stage configuration and independent low-resolution stream identity."""
    return {**main_contract, "stage": {"version": 1, "until": float(until),
            "blend": float(blend), "epochs": int(epochs),
            "low": contract(low_group, seed) if low_group is not None else None}}


def start_low_epoch(generator, seed, epoch):
    """An independent stream; each epoch is replayable, including low-loader wraps."""
    generator_for_epoch(generator, int(seed) ^ 0x5354414745, epoch)


def mark_low_batch(batch):
    return {**batch, "_fizgig_resume_stage": "low"}


def has_live_schedule(group):
    """An admitted pool is a fixed-capacity schedule not reconstructed by a fresh blueprint."""
    return any(bool(getattr(getattr(ds, "batch_manager", None), "live_pools", {}))
               for ds in getattr(group, "datasets", ()))


def restore_before_next_batch(batches, prefix_count, rng):
    """Restore after yielding the acknowledged prefix, before fetching any new input."""
    from fizgig.training.state_safety import restore_global_rng
    it = iter(batches)
    try:
        for _ in range(prefix_count):
            try:
                yield next(it)
            except StopIteration:
                raise RuntimeError("[resume] saved batch prefix exceeds available batches") from None
        restore_global_rng(rng)
        yield from it
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()
