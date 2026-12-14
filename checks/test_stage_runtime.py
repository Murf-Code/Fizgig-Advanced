from copy import deepcopy
import pytest
from fizgig.krea2.stage_runtime import validate_future, estimate_remaining

FIRST = dict(mp=1., epochs=3, optimizer="Inherit")
SECOND = dict(mp=.5, epochs=2, optimizer="Inherit")
THIRD = dict(mp=.25, epochs=3, optimizer="Muon-ME", lr=.00045, args="")
OLD = [FIRST, SECOND, THIRD]
VIEWS = {"whole-0.5", "whole-0.25"}


def test_live_edits_preserve_started_stage_and_clock():
    new = [FIRST, dict(SECOND, epochs=1), dict(THIRD, epochs=4)]
    assert validate_future(OLD, new, completed=2, available=VIEWS) == new
    with pytest.raises(ValueError, match="started stage"):
        validate_future(OLD, new, completed=4, available=VIEWS)
    with pytest.raises(ValueError, match="started stage"):
        validate_future(OLD, new, completed=3, mid_epoch=True, available=VIEWS)
    with pytest.raises(ValueError, match="total epoch"):
        validate_future(OLD, [FIRST, SECOND, dict(THIRD, epochs=4)], completed=2, available=VIEWS)
    assert OLD == [FIRST, SECOND, THIRD]


def test_uncached_resolution_and_crop_rejected():
    new = [FIRST, dict(SECOND, mp=.75), THIRD]
    with pytest.raises(ValueError, match="not cached"):
        validate_future(OLD, new, completed=1, available=VIEWS)
    with pytest.raises(ValueError, match="detail crops"):
        validate_future(OLD, OLD, completed=1, available=VIEWS, crops=True)


def test_measured_timing_never_fabricates_unknown_grid():
    a = dict(mp=1, optimizer="muon_me", lr=.00045, epochs=4, swap=26)
    b = dict(a, mp=.25, epochs=2)
    samples = [dict(a, seconds=10), dict(a, seconds=12), dict(a, seconds=100)]
    result = estimate_remaining([a,b], samples, completed=2)
    assert result["stages"][0] == dict(epochs=2, samples=3, seconds=24)
    assert result["stages"][1]["seconds"] is None and result["seconds"] is None
    result = estimate_remaining([a,b], samples + [dict(b, seconds=5)], completed=2)
    assert result["seconds"] == 34
    assert estimate_remaining([a], [dict(a, seconds=10, swap=25)])["seconds"] is None
