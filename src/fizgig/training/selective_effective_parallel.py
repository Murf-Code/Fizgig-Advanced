"""Bounded, opt-in CPU concurrency for the original reference Astra scorer.

No alternative arithmetic or thread-count mutation. One block at a time, one
pool per full probe, ordered results, all workers joined on failure. The
requested worker count is clamped to the available CPU thread budget.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import torch
from fizgig.training.selective_effective_score import pair_terms


def cpu_budget():
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(1, count or 1)


def requested_workers(value):
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("FIZGIG_ASTRA_REFERENCE_WORKERS must be 1, 2 or 4") from exc
    if n not in (1, 2, 4):
        raise ValueError("FIZGIG_ASTRA_REFERENCE_WORKERS must be 1, 2 or 4")
    return n


class ReferenceScorer:
    def __init__(self, requested=1):
        self.requested = requested_workers(requested)
        self.intraop = torch.get_num_threads()
        self.workers = max(1, min(self.requested, cpu_budget() // self.intraop))
        self.pool = None

    def __enter__(self):
        if self.workers > 1:
            self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="astra-reference")
        return self

    def __exit__(self, *_):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def _one(self, args):
        # Workers must not silently score using another intra-op setting.
        if torch.get_num_threads() != self.intraop:
            raise RuntimeError("Astra worker CPU thread setting differs from the reference")
        if any(x.device.type != "cpu" for x in args[:6]):
            raise RuntimeError("Astra reference scorer accepts only CPU snapshots")
        try:
            return pair_terms(*args)
        except torch.linalg.LinAlgError:
            return None

    def block(self, pairs):
        # Materialize views of this block only. No copied or historical
        # gradients are retained, and map returns the original pair order.
        pairs = list(pairs)
        if self.pool is None or len(pairs) <= 1:
            return [self._one(p) for p in pairs]
        return list(self.pool.map(self._one, pairs))
