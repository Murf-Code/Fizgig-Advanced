"""Optional, thread-local progress reporting for Image Prep folder loops."""
from contextvars import ContextVar
from contextlib import contextmanager

_callback = ContextVar("prep_progress_callback", default=None)


@contextmanager
def reporting(callback):
    token = _callback.set(callback)
    try:
        yield
    finally:
        _callback.reset(token)


def report(done, total):
    callback = _callback.get()
    if callback is not None:
        callback(done, total)


def tracked(items):
    """Count completed iterations, including continue paths, but not a stopped or failed item."""
    total = len(items)
    report(0, total)
    for i, item in enumerate(items, 1):
        yield item
        report(i, total)
