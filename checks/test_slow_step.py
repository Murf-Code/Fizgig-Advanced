"""Bounded slow-step diagnostics; no CUDA dependencies."""
from fizgig.training.slow_step import SlowStepWatch, WINDOW


def test_healthy_training_retains_only_latest_window():
    watch = SlowStepWatch(17, 26)
    watch.set_pass(64.1, 60)
    for _ in range(10000):
        assert watch.observe(3.9) is None
    assert len(watch.dts) == WINDOW
    assert list(watch.dts) == [3.9] * WINDOW

    # Three of the latest five steps are now slow; the median should trigger.
    assert watch.observe(66.0) is None
    assert watch.observe(66.0) is None
    warning = watch.observe(66.0)
    assert warning is not None
    assert "try 20" in warning
    assert "can indicate VRAM paging" in warning
    assert all(watch.observe(66.0) is None for _ in range(20))
    assert len(watch.dts) == WINDOW
