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


def test_rank_handoff_freezes_sampled_ema_not_raw():
    import torch
    from fizgig.krea2.stage_runtime import freeze_ema_factors, concat_native_factors
    torch.manual_seed(9)
    targets = {"layer": ("down", "up", "alpha")}
    raw = {"down": torch.randn(32, 64), "up": torch.randn(48, 32),
           "alpha": torch.tensor(16.)}
    # Deliberately different raw and EMA, and use the saved parameter order.
    avg_a = torch.randn_like(raw["down"]) * .1
    avg_b = torch.randn_like(raw["up"]) * .1
    identity = {"adapter": [["layer.1.weight", [48, 32]], ["layer.0.weight", [32, 64]]]}
    state = {"shadow": [avg_b, avg_a]}
    frozen = freeze_ema_factors(raw, state, identity, targets)
    residual = {"down": torch.randn(8, 64), "up": torch.zeros(48, 8),
                "alpha": torch.tensor(32.)}
    combined = concat_native_factors([frozen, residual], targets.values())
    assert combined["down"].shape == (40, 64)
    torch.testing.assert_close(combined["up"] @ combined["down"], .5 * avg_b @ avg_a)
    assert not torch.allclose(frozen["down"], raw["down"])
    assert frozen["alpha"] == raw["alpha"]
    with pytest.raises(ValueError, match="identity"):
        freeze_ema_factors(raw, state, {"adapter": []}, targets)
    with pytest.raises(ValueError, match="layout"):
        freeze_ema_factors(raw, {"shadow": [avg_a, avg_b]}, identity, targets)
