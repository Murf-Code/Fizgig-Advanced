"""Transactional evaluation cleanup, adapted from the validated epoch-safety research."""
import logging
import torch
from .ema import EMAWeights
from .numerical_safety import NumericalError


class StateRestorationError(NumericalError):
    """Training state is uncertain; continuing or saving is unsafe."""

log = logging.getLogger(__name__)


def restore_all(actions):
    """Attempt every independent cleanup; never suppress a failed restoration."""
    errors = []
    for name, action in actions:
        try:
            action()
        except BaseException as exc:
            log.exception("[boundary] restoration failed: %s", name)
            errors.append((name, exc))
    if errors:
        raise StateRestorationError("boundary restoration failed: " + ", ".join(n for n, _ in errors)) from errors[0][1]


class TransactionalEMA(EMAWeights):
    """Keep FP32 update arithmetic; make swaps non-nestable and fail closed."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poisoned = False

    def assert_raw(self):
        if self.poisoned or self._backup is not None:
            raise StateRestorationError("EMA training weights are not verified raw")

    @torch.no_grad()
    def update(self):
        self.assert_raw()
        super().update()

    @torch.no_grad()
    def swap_in(self):
        self.assert_raw()
        self.sync()  # a worker failure must occur before any raw-weight transaction starts
        self._backup = [p.detach().to("cpu", copy=True) for p in self.params]
        try:
            for p, shadow in zip(self.params, self.shadow):
                p.copy_(shadow)
        except BaseException:
            self.swap_out()
            raise

    @torch.no_grad()
    def swap_out(self):
        if self.poisoned or self._backup is None:
            raise StateRestorationError("EMA restoration without an active valid transaction")
        def restore(p, backup):
            p.copy_(backup)
            if not torch.equal(p.detach().cpu(), backup):
                raise RuntimeError("EMA raw-weight verification failed")
        try:
            restore_all([(f"EMA parameter {i}", lambda p=p, b=b: restore(p, b))
                         for i, (p, b) in enumerate(zip(self.params, self._backup))])
        except BaseException:
            self.poisoned = True
            raise
        self._backup = None

