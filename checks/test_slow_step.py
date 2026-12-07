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
    assert warning == "[vram] Training speed: 66.0 s/step. Possible spill into system RAM. If VRAM stays tight, consider Blocks Swap 20."
    assert len(warning) < 150
    assert all(watch.observe(66.0) is None for _ in range(20))
    assert len(watch.dts) == WINDOW


def test_max_swap_advisory():
    watch = SlowStepWatch(26, 26)
    watch.set_pass(1, 1)
    messages = [watch.observe(20) for _ in range(12)]
    assert [m for m in messages if m] == [
        "[vram] Training speed: 20.0 s/step. Possible spill into system RAM. If VRAM stays tight, consider a smaller batch or resolution."
    ]


def test_unsupported_swap_advisory():
    watch = SlowStepWatch(0, 0)
    watch.set_pass(1, 1)
    messages = [watch.observe(20) for _ in range(12)]
    assert len([m for m in messages if m]) == 1
    assert "smaller batch or resolution" in next(m for m in messages if m)
    assert "Blocks Swap" not in next(m for m in messages if m)
