"""Opt-in, bounded synchronized phase diagnostics; disabled during normal runs.

Forward includes preparation, backward includes replay/transfer waits, update
includes clipping/optimizer/EMA. Nested SOAP refresh stream timings are not
additional step time. Debug synchronization changes performance, so do not
use these measurements as an uninstrumented speed benchmark.
"""
import logging
import os
import time
from contextlib import contextmanager

logger = logging.getLogger(__name__)
_active = None


def requested_steps():
    if os.getenv("FIZGIG_PHASE_TIMING", "0") != "1":
        return 0
    try:
        return max(1, min(1000, int(os.getenv("FIZGIG_PHASE_TIMING_STEPS", "20"))))
    except ValueError:
        return 20


class PhaseTimer:
    def __init__(self, device, cuda, clock=time.perf_counter):
        self.device, self.cuda, self.clock = device, cuda, clock
        self.seconds, self.refreshes = {}, []
        self.cuda.synchronize(device)
        self.last = self.clock()

    def mark(self, name):
        self.cuda.synchronize(self.device)
        now = self.clock()
        self.seconds[name] = self.seconds.get(name, 0.) + now-self.last
        self.last = now

    def begin_refresh(self, kind, device):
        with self.cuda.device(device):
            start = self.cuda.Event(enable_timing=True)
            end = self.cuda.Event(enable_timing=True)
            start.record(self.cuda.current_stream(device))
        return kind, device, start, end

    def end_refresh(self, event):
        kind, device, start, end = event
        end.record(self.cuda.current_stream(device))
        self.refreshes.append((kind, start, end))

    def report(self):
        # mark() has already synchronized all preceding training work.
        nested = {}
        for kind, start, end in self.refreshes:
            n, ms = nested.get(kind, (0, 0.))
            nested[kind] = (n+1, ms+start.elapsed_time(end))
        return self.seconds, nested


def begin(device, enabled):
    global _active
    if not enabled or getattr(device, "type", "") != "cuda":
        _active = None
        return None
    import torch
    _active = PhaseTimer(device, torch.cuda)
    return _active


@contextmanager
def soap_refresh(kind, device):
    timer = _active
    if timer is None or getattr(device, "type", "") != "cuda":
        yield
        return
    event = timer.begin_refresh(kind, device)
    try:
        yield
    finally:
        timer.end_refresh(event)


def finish(timer, step):
    global _active
    try:
        if timer is None:
            return
        phases, nested = timer.report()
        details = " ".join(f"{name}={seconds:.3f}s" for name, seconds in phases.items())
        refresh = " ".join(f"SOAP_{name}={ms/1000:.3f}s({n} factors)" for name,(n,ms) in nested.items())
        cuda, device = timer.cuda, timer.device
        logger.info("[phase-timing] batch %s: %s %s | allocated %.2f GiB reserved %.2f GiB peak reserved %.2f GiB",
                    step, details, refresh, cuda.memory_allocated(device)/2**30,
                    cuda.memory_reserved(device)/2**30, cuda.max_memory_reserved(device)/2**30)
    finally:
        _active = None


def clear():
    global _active
    _active = None
