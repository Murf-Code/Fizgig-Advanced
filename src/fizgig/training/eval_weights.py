"""Exact raw-weight restoration around schedule-free inference/export.

The schedule-free average is reached by the optimizer's eval transform.
Its inverse train transform is not bitwise reversible in BF16 or FP32.
Keep a bounded CPU backup of the raw factors instead, and restore the
original train-mode flags without another arithmetic transformation.
"""
from contextlib import contextmanager

import torch

from fizgig.training.epoch_safety import StateRestorationError, restore_all


def schedule_free(optimizer):
    return (optimizer is not None
            and callable(getattr(optimizer, "eval", None))
            and any(g.get("use_schedulefree") for g in optimizer.param_groups))


class ScheduleFreeWeights:
    def __init__(self, optimizer):
        if not schedule_free(optimizer):
            raise ValueError("Expected a schedule-free optimizer")
        self.optimizer = optimizer
        self._backup = None
        self.poisoned = False

    def assert_raw(self):
        if self.poisoned or self._backup is not None:
            raise StateRestorationError("Schedule-free raw training weights are uncertain")
        if any(g.get("use_schedulefree") and not g.get("train_mode")
               for g in self.optimizer.param_groups):
            raise StateRestorationError("Schedule-free optimizer is not in train mode")

    @contextmanager
    def averaged(self):
        self.swap_in()
        try:
            yield
        finally:
            self.swap_out()

    @torch.no_grad()
    def swap_in(self):
        self.assert_raw()
        groups = [g for g in self.optimizer.param_groups if g.get("use_schedulefree")]
        backup = [(p, p.detach().to("cpu", copy=True))
                  for g in groups for p in g["params"]
                  if self.optimizer.state.get(p, {}).get("z") is not None]
        self._backup = (groups, backup)
        try:
            self.optimizer.eval()
        except BaseException:
            self.swap_out()
            raise

    @torch.no_grad()
    def swap_out(self):
        if self.poisoned or self._backup is None:
            raise StateRestorationError("Schedule-free restoration without a valid transaction")
        groups, backup = self._backup

        def restore(p, raw):
            p.copy_(raw)
            if not torch.equal(p.detach().cpu(), raw):
                raise RuntimeError("Schedule-free raw-weight verification failed")

        actions = [(f"schedule-free parameter {i}", lambda p=p, raw=raw: restore(p, raw))
                   for i, (p, raw) in enumerate(backup)]
        actions += [("schedule-free train mode", lambda g=g: g.__setitem__("train_mode", True))
                    for g in groups]
        try:
            restore_all(actions)
        except BaseException:
            self.poisoned = True
            raise
        self._backup = None
