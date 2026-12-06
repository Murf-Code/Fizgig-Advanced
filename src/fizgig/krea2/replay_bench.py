"""Opt-in experiment only: measure replay copies separately from weight waits.

Event brackets measure compute-stream intervals, not isolated PCIe bandwidth.
Host elapsed includes Python, staging, and synchronization. The two overlap;
do not add them. No per-copy synchronization is introduced.
"""
import collections
import hashlib
import json
import logging
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


class ReplayTransfers:
    def __init__(self, device):
        self.device = device
        self.rows = []

    @contextmanager
    def measure(self, label, nbytes=0):
        stream = torch.cuda.current_stream(self.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        t = time.perf_counter()
        try:
            yield
        finally:
            host_ms = (time.perf_counter() - t) * 1000
            end.record(stream)
            self.rows.append((label, nbytes, host_ms, start, end))

    def report(self):
        # Caller synchronizes once after the measured update.
        totals = collections.defaultdict(lambda: dict(calls=0, bytes=0, host_ms=0., stream_ms=0.))
        for label, nbytes, host_ms, start, end in self.rows:
            d = totals[label]
            d["calls"] += 1
            d["bytes"] += nbytes
            d["host_ms"] += host_ms
            d["stream_ms"] += start.elapsed_time(end)
        return dict(totals)


def tensor_bytes(t):
    return t.numel() * t.element_size()


def digest_tensors(items):
    h = hashlib.sha256()
    for name, t in items:
        if t is None:
            h.update((name + ":None").encode())
            continue
        t = t.detach().cpu().contiguous()
        h.update(str((name, tuple(t.shape), str(t.dtype))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class ReplayBench:
    """Bounded benchmark of real training updates. No profiling in speed arms."""
    MODES = ("baseline", "keep-final", "diagnostic", "parity-baseline", "parity-keep-final",
             "keep-blocks", "parity-keep-blocks")
    BLOCK_CAP = 288 * 1024 * 1024

    def __init__(self, mode, device, driver, dit, output_dir, metadata):
        if mode not in self.MODES:
            raise ValueError("Unknown FIZGIG_REPLAY_BENCH mode: " + mode)
        if not torch.cuda.is_available() or torch.device(device).type != "cuda":
            raise RuntimeError("Replay benchmark requires CUDA")
        self.mode, self.device, self.driver, self.dit = mode, device, driver, dit
        self.warmup = max(1, int(os.getenv("FIZGIG_REPLAY_WARMUP", "5")))
        self.count = max(1, int(os.getenv("FIZGIG_REPLAY_STEPS", "20")))
        self.parity = mode.startswith("parity-")
        self.parity_at = max(1, int(os.getenv("FIZGIG_REPLAY_PARITY_AT", "1")))
        self.local_steps = 0
        self.rows = []
        self.index = 0
        self.output_dir = Path(output_dir)
        self.metadata = dict(metadata, device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__))
        self.initial = None
        self.driver._replay_keep_final = mode in ("keep-final", "parity-keep-final")
        self.driver._replay_block_cap = self.BLOCK_CAP if mode in ("keep-blocks", "parity-keep-blocks") else 0
        self.driver._replay_track_residency = True
        self._parity_artifact = None
        logger.info("[replay-bench] %s warmup=%d measured=%d parity=%s",
                    mode, self.warmup, self.count, self.parity)

    def begin(self, step, keys):
        self.local_steps += 1
        if self.parity and self.local_steps != self.parity_at:
            return None
        if not self.parity and self.index >= self.warmup + self.count:
            return None
        self.driver._replay_capture_inputs = self.parity
        self.driver._replay_transfers = ReplayTransfers(self.device) if self.mode == "diagnostic" else None
        if self.parity or self.initial is None:
            self.initial = digest_tensors((n,p) for n,p in self.dit.named_parameters() if p.requires_grad)
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        self.index += 1
        return (time.perf_counter(), step, self.index, int(free), int(total), time.time(),
                self.driver.selective_state_dict() if self.driver.selective_global_replay else None,
                hashlib.sha256(repr(keys).encode()).hexdigest())

    def capture(self, token, loss):
        if token is None or not self.parity:
            return
        # Separate numerical arm, never included in the speed report.
        grads = {n: p.grad.detach().cpu().clone() if p.grad is not None else None
                 for n,p in self.dit.named_parameters() if p.requires_grad}
        artifact = dict(initial_sha256=self.initial,
                        input_sha256=self.driver._replay_input_sha256,
                        item_sha256=token[-1], selective_before=token[-2], loss=float(loss.detach().cpu()),
                        metadata=self.metadata,
                        gradients=grads)
        artifact["initial_parameters"] = {n: p.detach().cpu().clone() for n,p in self.dit.named_parameters() if p.requires_grad}
        self._parity_artifact = artifact

    def finish(self, token, loss, selective_state):
        if token is None:
            return
        start, step, index, free0, total, wall_begin, selective_before, item = token
        torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - start
        free1, _ = torch.cuda.mem_get_info(self.device)
        row = dict(mode=self.mode, step=step, index=index, warm=index>self.warmup,
                   wall_begin=wall_begin, wall_end=time.time(), selective_before=selective_before,
                   seconds=seconds, item_sha256=item,
                   loss=float(loss.detach().cpu()),
                   allocated_peak_bytes=torch.cuda.max_memory_allocated(self.device),
                   reserved_peak_bytes=torch.cuda.max_memory_reserved(self.device),
                   boundary_min_free_bytes=min(free0, int(free1)), total_bytes=total,
                   selective=selective_state)
        row["residency"] = dict(self.driver._replay_residency)
        if self._parity_artifact is not None:
            artifact = self._parity_artifact
            artifact["updated_parameters"] = {n: p.detach().cpu().clone() for n,p in self.dit.named_parameters() if p.requires_grad}
            artifact["residency"] = row["residency"]
            path = self.output_dir / ("replay-" + self.mode + ".pt")
            torch.save(artifact, path)
            self._parity_artifact = None
            logger.info("[replay-bench] parity artifact %s", path)
        if self.driver._replay_transfers is not None:
            row["transfers"] = self.driver._replay_transfers.report()
        self.driver._replay_transfers = None
        self.driver._replay_capture_inputs = False
        logger.info("[replay-bench-row] %s", json.dumps(row))
        self.rows.append(row)
        if index == self.warmup + self.count and not self.parity:
            warm = [r for r in self.rows if r["warm"]]
            summary = dict(mode=self.mode, n=len(warm),
                           median_seconds=statistics.median(r["seconds"] for r in warm),
                           mean_seconds=statistics.mean(r["seconds"] for r in warm),
                           p90_seconds=sorted(r["seconds"] for r in warm)[max(0, (9*len(warm)+9)//10-1)],
                           max_retained_bytes=max(r["residency"]["retained_bytes"] for r in warm),
                           min_retained_count=min(r["residency"]["retained_count"] for r in warm),
                           allocated_peak_bytes=max(r["allocated_peak_bytes"] for r in warm),
                           reserved_peak_bytes=max(r["reserved_peak_bytes"] for r in warm),
                           boundary_min_free_bytes=min(r["boundary_min_free_bytes"] for r in warm),
                           wall_begin=warm[0]["wall_begin"], wall_end=warm[-1]["wall_end"])
            logger.info("[replay-bench-summary] %s", json.dumps(summary))
            path = self.output_dir / ("replay-" + self.mode + ".json")
            path.write_text(json.dumps(dict(summary=summary, metadata=self.metadata,
                initial_sha256=self.initial, rows=self.rows), indent=2), encoding="utf-8")
