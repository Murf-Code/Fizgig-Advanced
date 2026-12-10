"""Synthetic hardware cases; these are not actual device calibration results."""
import pytest

from fizgig.families.hardware_plan import Budget, Candidate, PhasePeak, assess, choose


def recipe(precision, swap, gpu, host, *, seconds=None, group="", unavailable=""):
    return Candidate(precision, swap, tuple(PhasePeak(gpu, host) for _ in range(3)),
                     unavailable, seconds, group)


@pytest.mark.parametrize("vram", [8, 12, 16, 24, 32, 48])
@pytest.mark.parametrize("ram", [16, 32, 64, 128])
@pytest.mark.parametrize("fraction", [0.5, 0.8, 1.0])
def test_synthetic_hardware_matrix(vram, ram, fraction):
    candidates = [recipe("int8", 26, 8, 25), recipe("int8", 10, 16, 14),
                  recipe("refined_int4", 22, 8.5, 16), recipe("bf16", 0, 30, 24)]
    budget = Budget(vram*fraction, ram*fraction, 1, 2)
    chosen, all_results = choose(candidates, budget)
    assert bool(chosen) == any(a.status == "fits" for a in all_results)
    if chosen:
        assert chosen.gpu_peak_gib + 1 <= budget.gpu_free_gib
        assert chosen.host_peak_gib + 2 <= budget.host_available_gib
    # More availability cannot make a fixed candidate infeasible.
    larger = Budget(vram, ram, 1, 2)
    for a in all_results:
        if a.status == "fits":
            assert assess(a.candidate, larger).status == "fits"


def test_point_three_margin_accepts_tight_fit_without_waiving_host_budget():
    from fizgig.families.vram_plan import DEFAULT_MARGIN_GB
    assert DEFAULT_MARGIN_GB == 0.3
    budget = Budget(10.8, 48, DEFAULT_MARGIN_GB, 2)
    assert assess(recipe("refined_int4", 26, 10.4, 40), budget).status == "fits"
    assert assess(recipe("refined_int4", 26, 10.6, 40), budget).status == "no_fit"
    assert assess(recipe("refined_int4", 26, 10.4, 47), budget).status == "no_fit"
    assert assess(recipe("refined_int4", 26, 10.4, 40), Budget(10.8, 48, 1.5, 2)).status == "no_fit"


def test_same_gpu_different_host_memory():
    native = recipe("int8", 26, 9, 29)
    refined = recipe("refined_int4", 22, 9, 17)
    assert choose([native, refined], Budget(12, 24, 1, 2))[0].candidate == refined
    assert choose([native, refined], Budget(12, 48, 1, 2))[0].candidate == native


def test_overrides_no_silent_substitution():
    native = recipe("int8", 26, 9, 29)
    refined = recipe("refined_int4", 22, 9, 17)
    budget = Budget(12, 24, 1, 2)
    for kwargs in ({"precision": "int8"}, {"swap": 26}):
        selected, results = choose([native, refined], budget, **kwargs)
        assert selected is None and len(results) == 1
        assert "system RAM" in results[0].reason
    assert choose([native, refined], budget, swap=22)[0].candidate == refined


def test_phase_peaks_and_unknown_are_not_fit():
    candidate = Candidate("refined_int4", 22,
                          (PhasePeak(6, 24), PhasePeak(9, 12), PhasePeak(11, 16)))
    result = assess(candidate, Budget(12, 25, 2, 2))
    assert result.status == "no_fit" and "VRAM" in result.reason and "system RAM" in result.reason
    assert assess(candidate, Budget(13, 26, 2, 2)).status == "fits"
    assert assess(candidate, Budget(13, None, 2, 2)).status == "unknown"
    assert assess(Candidate("int8", 0, None), Budget(48, 64, 1, 2)).status == "unknown"
    assert assess(Candidate("refined_int4", 0, None, "archive missing"),
                  Budget(48, 64, 1, 2)).status == "unavailable"


def test_timing_calibration_and_deterministic_preference():
    budget = Budget(24, 64, 1, 2)
    native = recipe("int8", 26, 9, 24, seconds=8, group="matched")
    faster = recipe("refined_int4", 22, 9, 16, seconds=7, group="matched")
    near = recipe("refined_int4", 22, 9, 16, seconds=7.9, group="matched")
    foreign = recipe("refined_int4", 22, 9, 16, seconds=4, group="other")
    for a, expected in [(faster, faster), (near, near), (foreign, native)]:
        assert choose([native, a], budget)[0].candidate == expected
        assert choose([a, native], budget)[0].candidate == expected


def test_invalid_and_duplicate_inputs_rejected():
    with pytest.raises(ValueError):
        PhasePeak(float("nan"), 1)
    with pytest.raises(ValueError):
        Budget(12, 32, -1, 2)
    c = recipe("int8", 0, 9, 10)
    with pytest.raises(ValueError):
        choose([c, c], Budget(12, 32, 1, 2))

@pytest.mark.parametrize("total,available,limit,expected", [
    (32, 24, None, (32, 24)),
    (64, 48, None, (64, 48)),
    (256, 200, (32, 20), (32, 20)),
    (64, 10, (32, 20), (32, 10)),
    (32, 35, None, (32, 32)),
    (32, 0, None, (32, 0)),
])
def test_host_snapshot(total, available, limit, expected):
    from types import SimpleNamespace
    from fizgig.families.hardware_plan import host_memory_snapshot
    gib = 2**30
    snapshot = host_memory_snapshot(
        virtual_memory=lambda: SimpleNamespace(total=total*gib, available=available*gib),
        container_limit=lambda: None if limit is None else tuple(n*gib for n in limit))
    assert (snapshot["host_total_gib"], snapshot["host_available_gib"]) == expected


def test_host_snapshot_unavailable_is_not_zero():
    from fizgig.families.hardware_plan import host_memory_snapshot

    def unavailable():
        raise OSError("telemetry unavailable")

    assert host_memory_snapshot(virtual_memory=unavailable, container_limit=lambda: None) == {
        "host_total_gib": None, "host_available_gib": None}

def test_krea2_locked_projection_storage(monkeypatch):
    monkeypatch.delenv("FIZGIG_EXPERIMENTAL_STREAM_RING", raising=False)
    from fizgig.families.hardware_plan import krea2_replay_storage
    from fizgig.krea2.refined_int4_archive import PAYLOAD_BYTES
    # Actual public Krea2 main block geometry, no tensors allocated.
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    native = krea2_replay_storage(inventory, "int8", 26, 1.0)
    refined = krea2_replay_storage(inventory, "refined_int4", 26, 1.0)
    assert refined["main_weights_gib"] * 2**30 == PAYLOAD_BYTES
    assert refined["host_masters_gib"] == refined["main_weights_gib"]
    assert refined["gpu_main_weights_gib"] == refined["host_staging_max_gib"]
    assert refined["streamed_blocks"] == 28 and refined["ring_slots"] == 2
    assert refined["host_replay_modeled_gib"] == native["host_replay_modeled_gib"]
    assert refined["host_masters_gib"] < native["host_masters_gib"]
    less = krea2_replay_storage(inventory, "refined_int4", 22, 1.0)
    assert less["streamed_blocks"] == 24
    assert less["gpu_main_weights_gib"] == 3 * refined["gpu_main_weights_gib"]
    assert less["host_masters_gib"] < refined["host_masters_gib"]
    resident = krea2_replay_storage(inventory, "refined_int4", 0, 1.0)
    assert resident["host_masters_gib"] == 0
    assert resident["gpu_main_weights_gib"] == refined["main_weights_gib"]
    assert krea2_replay_storage(inventory[:-1], "int8", 26, 1.0) is None
    assert krea2_replay_storage(inventory, "refined_int4", -1, 1.0) is None



def test_tied_speed_prefers_balanced_headroom():
    tight = recipe("refined_int4", 22, 10.99, 29.99, seconds=8, group="matched")
    safe = recipe("refined_int4", 26, 8, 20, seconds=8, group="matched")
    assert choose([tight, safe], Budget(12, 32, 1, 2))[0].candidate == safe


def test_launch_assessment_rejects_known_shortfall_not_unknown():
    from fizgig.families.hardware_plan import enforce_launch_assessment
    plan = dict(precision="int8", reason="no fit", exact_targets=True,
                total_gb=9.7, free_gb=1., host_fit=None, fits=False)
    with pytest.raises(RuntimeError, match="VRAM"):
        enforce_launch_assessment(plan)
    with pytest.raises(RuntimeError, match="Memory preflight"):
        enforce_launch_assessment(dict(plan, total_gb=None, host_fit=False))
    unknown = dict(plan, precision="refined_int4", total_gb=None)
    assert enforce_launch_assessment(unknown, qualification=True) == "unknown"
    with pytest.raises(RuntimeError, match="Auto requires"):
        enforce_launch_assessment(unknown)


@pytest.mark.parametrize("gpu,host,expected", [
    (0.25, 4., {"VRAM", "system RAM"}),
    (12., 4., {"system RAM"}),
    (0.25, 32., {"VRAM"}),
    (12., 32., set()),
    (None, None, set()),
])
def test_exact_storage_shortfalls(gpu, host, expected):
    from fizgig.families.hardware_plan import storage_shortfalls, enforce_launch_assessment
    components = dict(gpu_main_weights_gib=.5, host_masters_gib=6.,
                      host_staging_max_gib=100., host_replay_modeled_gib=100.)
    failures = storage_shortfalls(components, gpu, host)
    assert set(failures) == expected
    plan = dict(precision="refined_int4", reason="known weight-storage shortfall",
                gpu_storage_fit=False if "VRAM" in failures else None,
                host_fit=False if "system RAM" in failures else None,
                total_gb=None, free_gb=gpu, fits=False, exact_targets=True)
    if expected:
        with pytest.raises(RuntimeError, match="Memory preflight"):
            enforce_launch_assessment(plan, qualification=True)
    else:
        assert enforce_launch_assessment(plan, qualification=True) == "unknown"


@pytest.mark.parametrize("vram", [8, 12, 16, 24, 32, 48, 96])
@pytest.mark.parametrize("ram", [32, 64, 128])
@pytest.mark.parametrize("fraction", [.6, .85, 1.])
def test_provisional_replay_hardware_matrix(vram, ram, fraction):
    from fizgig.families.hardware_plan import (
        krea2_estimated_candidates, choose_replay_estimate, REPLAY_HOST_MARGIN_GIB)
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    budget = Budget(vram*fraction, ram*fraction, 1.5, REPLAY_HOST_MARGIN_GIB)
    candidates = krea2_estimated_candidates(inventory, 24.48, 1.048576,
        native_peak=lambda n: 19.1-.42*n, refined_available=True,
        host_available_gib=budget.host_available_gib, host_total_gib=ram)
    assert len(candidates) == 54
    selected, results = choose_replay_estimate(candidates, budget)
    assert bool(selected) == any(a.status == "fits" for a in results)
    if selected:
        assert selected.gpu_peak_gib + budget.gpu_margin_gib <= budget.gpu_free_gib
        assert selected.host_peak_gib + budget.host_margin_gib <= budget.host_available_gib
    # A high-end GPU is not a substitute for physical RAM.
    if vram >= 32 and ram == 32 and fraction == .6:
        assert selected is not None
        assert selected.candidate.precision == "refined_int4"
        assert selected.candidate.swap == 0
    if vram >= 24 and ram >= 64 and fraction == 1.:
        assert selected is not None and selected.candidate.precision == "int8"
        assert selected.candidate.swap == 0
    for n in (0, 22, 26):
        pinned, matches = choose_replay_estimate(candidates, budget, swap=n)
        assert all(a.candidate.swap == n for a in matches)
        if pinned:
            assert pinned.candidate.swap == n
    assert choose_replay_estimate(candidates, Budget(vram, None, 1.5, 2))[0] is None


def test_phase15_rank_resolution_growth_never_understates_measured_points():
    from fizgig.families.hardware_plan import (replay_workload_growth,
        REPLAY_RESERVED_ANCHOR_GIB, REPLAY_R64_RESERVED_MIB, REPLAY_1248_RESERVED_MIB)
    for p in ("int8", "refined_int4"):
        base = REPLAY_RESERVED_ANCHOR_GIB[p]
        rank64, res = replay_workload_growth(p, 64, 1024**2/1e6, 0.)
        assert base + rank64 + res >= REPLAY_R64_RESERVED_MIB[p]/1024
        rank32, res = replay_workload_growth(p, 32, 1248**2/1e6, 0.)
        assert base + rank32 + res >= REPLAY_1248_RESERVED_MIB[p]/1024
        rank128, highres = replay_workload_growth(p, 128, 2., 0.)
        assert rank128 > rank64 and highres > res
        assert replay_workload_growth(p, 64, 1., 5.)[0] == 5.


def test_native_load_mode_does_not_regress_when_more_ram_is_available():
    from fizgig.families.hardware_plan import krea2_estimated_candidates, assess, REPLAY_HOST_MARGIN_GIB
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144), "attn.wv": (1536,6144),
              "attn.gate": (6144,6144), "attn.wo": (6144,6144), "mlp.up": (16384,6144),
              "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    inventory = [(f"blocks.{i}.{name}", shape) for i in range(28) for name,shape in shapes.items()]
    for available in (30.06, 30.08, 31.99, 32., 32.1, 33.):
        candidates = krea2_estimated_candidates(inventory,24.48,1.048576,
            native_peak=lambda n: 19.1-.42*n, swaps=(26,),
            host_available_gib=available, host_total_gib=32)
        c = candidates[0]
        assert c.native_load_mode == ("full" if 24.48+6e9/2**30+REPLAY_HOST_MARGIN_GIB <= available else "stream")
        assert assess(c,Budget(24.,available,1.5,REPLAY_HOST_MARGIN_GIB)).status == "fits"


def test_auto_budget_unknown_is_not_launch_permission():
    import pytest
    from fizgig.families.hardware_plan import enforce_launch_assessment
    with pytest.raises(RuntimeError,match="Auto requires"):
        enforce_launch_assessment(dict(precision="int8",total_gb=None,free_gb=10.,fits=False),
                                  require_auto_budget=True)


def test_replay_pressure_trial_retains_native_when_healthy():
    from fizgig.families.hardware_plan import choose_replay_estimate
    budget = Budget(12., 32., .3, 2.)
    native = recipe("int8", 22, 10., 25.)
    packed = recipe("refined_int4", 22, 9., 20.)
    assert choose_replay_estimate([native, packed], budget,
                                  pressure_trial=True)[0].candidate == native


@pytest.mark.parametrize("gpu,host", [(11.4, 25.), (10., 29.)])
def test_replay_pressure_trial_can_choose_packed(gpu, host):
    from fizgig.families.hardware_plan import choose_replay_estimate
    budget = Budget(12., 32., .3, 2.)
    native = recipe("int8", 22, gpu, host)
    packed = recipe("refined_int4", 22, 9., 20.)
    assert choose_replay_estimate([native, packed], budget)[0].candidate == native
    assert choose_replay_estimate([native, packed], budget,
                                  pressure_trial=True)[0].candidate == packed
    assert choose_replay_estimate([native, packed], budget, precision="int8",
                                  pressure_trial=True)[0].candidate == native
    assert choose_replay_estimate([native, packed], budget, swap=22,
                                  pressure_trial=True)[0].candidate == packed


def test_replay_pressure_trial_prefers_healthy_native_and_never_waives_budget():
    from fizgig.families.hardware_plan import choose_replay_estimate
    budget = Budget(12., 32., .3, 2.)
    tight = recipe("int8", 22, 11.4, 25.)
    healthy = recipe("int8", 26, 9., 26.)
    packed = recipe("refined_int4", 20, 9., 20.)
    bad_host = recipe("refined_int4", 22, 9., 31.)
    bad_gpu = recipe("refined_int4", 24, 12., 20.)
    assert choose_replay_estimate([tight, healthy, packed], budget,
                                  pressure_trial=True)[0].candidate == healthy
    assert choose_replay_estimate([tight, bad_host, bad_gpu], budget,
                                  pressure_trial=True)[0].candidate == tight
    assert choose_replay_estimate([tight, healthy, packed], budget, swap=22,
                                  pressure_trial=True)[0].candidate == tight
    assert choose_replay_estimate([bad_host, bad_gpu], budget,
                                  pressure_trial=True)[0] is None


@pytest.mark.parametrize("rank,mp", [(64, 1024**2/1e6), (32, 1248**2/1e6),
                                     (64, 1248**2/1e6), (128, 2.)])
def test_capacity_policy_uses_requested_workload_without_reducing_allowances(rank, mp):
    from fizgig.families.hardware_plan import (
        krea2_estimated_candidates, choose_replay_estimate, REPLAY_DEVICE_ALLOWANCE_GIB,
        REPLAY_RESERVED_ANCHOR_GIB, replay_workload_growth)
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144),
              "attn.wv": (1536,6144), "attn.gate": (6144,6144), "attn.wo": (6144,6144),
              "mlp.up": (16384,6144), "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name,shape in shapes.items()]
    candidates = krea2_estimated_candidates(inventory, 24.48, mp, rank=rank,
        native_peak=lambda n: None, swaps=(26,), refined_available=True,
        host_available_gib=64., host_total_gib=64., previews=True)
    native, packed = candidates
    for c in candidates:
        growth, area = replay_workload_growth(c.precision, rank, mp, 0.)
        assert c.peaks[1].gpu_gib == pytest.approx(
            REPLAY_RESERVED_ANCHOR_GIB[c.precision] + REPLAY_DEVICE_ALLOWANCE_GIB + growth + area)
        assert c.peaks[2].gpu_gib == pytest.approx(c.peaks[1].gpu_gib + 1.)
    def peak(c, key):
        return max(getattr(p, key) for p in c.peaks)
    gpu = max(peak(native,"gpu_gib"), peak(packed,"gpu_gib")) + 2.
    host = max(peak(native,"host_gib"), peak(packed,"host_gib")) + 5.
    assert choose_replay_estimate(candidates, Budget(gpu,host,.3,2.),
                                  pressure_trial=True)[0].candidate == native
    # Physical host savings can make the same rank/MP feasible in packed
    # precision even when GPU peak is not lower. Do not lower the workload.
    tight_host = peak(packed,"host_gib") + 2.
    assert tight_host < peak(native,"host_gib") + 2.
    chosen, assessments = choose_replay_estimate(candidates, Budget(gpu,tight_host,.3,2.),
                                                pressure_trial=True)
    assert chosen.candidate == packed
    assert assessments[0].status == "no_fit"
    assert choose_replay_estimate(candidates, Budget(gpu,tight_host,.3,2.),
                                  precision="int8", pressure_trial=True)[0] is None
    assert choose_replay_estimate(candidates, Budget(.1,tight_host,.3,2.),
                                  pressure_trial=True)[0] is None


def test_capacity_policy_does_not_trade_precision_for_fewer_swaps():
    from fizgig.families.hardware_plan import choose_replay_estimate
    budget = Budget(12., 48., .3, 2.)
    native = recipe("int8", 26, 10.5, 30.)
    packed = recipe("refined_int4", 18, 9., 20.)
    assert choose_replay_estimate([packed, native], budget,
                                  pressure_trial=True)[0].candidate == native


@pytest.mark.parametrize("pictures", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("precision", ["int8", "refined_int4"])
def test_fixed_batch_replay_storage_and_budget(pictures, precision):
    from fizgig.families.hardware_plan import krea2_replay_storage, krea2_estimated_candidates
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    one = krea2_replay_storage(inventory, precision, 26, 1.)
    many = krea2_replay_storage(inventory, precision, 26, 1., pictures)
    assert many["host_replay_modeled_gib"] == pictures * one["host_replay_modeled_gib"]
    assert all(many[k] == one[k] for k in one if k != "host_replay_modeled_gib")
    def candidates(n):
        return krea2_estimated_candidates(inventory, 24.48, 1., native_peak=lambda swap: 0.,
             swaps=[26], refined_available=True, pictures=n, batch_extra_gib=3.2*(n-1),
             host_available_gib=48., host_total_gib=64.)
    a = next(c for c in candidates(1) if c.precision == precision)
    b = next(c for c in candidates(pictures) if c.precision == precision)
    assert b.peaks[1].gpu_gib == pytest.approx(a.peaks[1].gpu_gib + 3.2*(pictures-1))
    assert b.peaks[1].host_gib == pytest.approx(a.peaks[1].host_gib + (pictures-1)*one["host_replay_modeled_gib"])
    for host in (24., 48.):
        for free in (10.8, 22., 32.):
            budget = Budget(free, host, .75, 2.)
            if assess(a, budget).status == "no_fit":
                assert assess(b, budget).status == "no_fit"


def test_cpu_ema_adds_host_budget_without_unqualified_gpu_discount():
    from fizgig.families.hardware_plan import krea2_estimated_candidates, assess, Budget
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    kwargs = dict(native_peak=lambda n: 19.1-.42*n, swaps=(26,),
                  refined_available=True, host_available_gib=64., host_total_gib=64.,
                  previews=True)
    base = krea2_estimated_candidates(inventory, 24.48, 1., **kwargs)
    cpu = krea2_estimated_candidates(inventory, 24.48, 1., ema_host_gib=1.2, **kwargs)
    assert len(base) == len(cpu) == 2
    for before, after in zip(base, cpu):
        assert before.precision == after.precision
        assert [p.gpu_gib for p in before.peaks] == [p.gpu_gib for p in after.peaks]
        assert before.peaks[0].host_gib == after.peaks[0].host_gib
        assert after.peaks[1].host_gib == pytest.approx(before.peaks[1].host_gib + 1.2)
        assert after.peaks[2].host_gib == pytest.approx(before.peaks[2].host_gib + 1.2)
        budget = Budget(100., max(p.host_gib for p in before.peaks)+2., .3, 2.)
        assert assess(before, budget).status == "fits"
        if max(p.host_gib for p in after.peaks) > max(p.host_gib for p in before.peaks):
            assert assess(after, budget).status == "no_fit"


@pytest.mark.parametrize("override,swap,slots", [
    ("3", 22, 3), ("4", 22, 4), ("4", 25, 3), ("4", 26, 2),
    ("4", 0, 0), ("5", 22, 2), ("bad", 22, 2), ("1", 22, 2),
])
@pytest.mark.parametrize("precision", ["bf16", "int8", "refined_int4"])
def test_krea2_experimental_ring_storage(monkeypatch, override, swap, slots, precision):
    from fizgig.families.hardware_plan import krea2_replay_storage
    names = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo",
             "mlp.up", "mlp.gate", "mlp.down")
    inventory = [(f"blocks.{i}.{name}", (64, 64)) for i in range(28) for name in names]
    monkeypatch.delenv("FIZGIG_EXPERIMENTAL_STREAM_RING", raising=False)
    baseline = krea2_replay_storage(inventory, precision, swap, 1.0)
    monkeypatch.setenv("FIZGIG_EXPERIMENTAL_STREAM_RING", override)
    result = krea2_replay_storage(inventory, precision, swap, 1.0)
    block = result["main_weights_gib"] / 28
    assert result["ring_slots"] == slots
    assert result["streamed_blocks"] == (swap + slots if swap else 0)
    assert result["gpu_main_weights_gib"] == baseline["gpu_main_weights_gib"]
    assert result["host_masters_gib"] == result["streamed_blocks"] * block
    assert result["host_staging_max_gib"] == slots * block
    assert result["host_replay_modeled_gib"] == baseline["host_replay_modeled_gib"]


@pytest.mark.parametrize("expandable", [False, True])
@pytest.mark.parametrize("precision", ["int8", "refined_int4", "bf16"])
@pytest.mark.parametrize("swap", [0, 22, 26])
def test_full_size_krea2_weight_storage_allocator_trace(monkeypatch, expandable, precision, swap):
    """Exercise real projection sizes, not a real forward/training peak."""
    from memsim_allocator import SimulatedCard, SimulatedOOM, GB
    from fizgig.families.hardware_plan import krea2_replay_storage

    monkeypatch.delenv("FIZGIG_EXPERIMENTAL_STREAM_RING", raising=False)
    shapes = {"attn.wq": (6144, 6144), "attn.wk": (1536, 6144),
              "attn.wv": (1536, 6144), "attn.gate": (6144, 6144),
              "attn.wo": (6144, 6144), "mlp.up": (16384, 6144),
              "mlp.gate": (16384, 6144), "mlp.down": (6144, 16384)}
    inventory = [(f"blocks.{i}.{name}", shape)
                 for i in range(28) for name, shape in shapes.items()]
    storage = krea2_replay_storage(inventory, precision, swap, 1.0)
    block_bytes = round(storage["main_weights_gib"] * GB) // 28

    def allocate_weights(card):
        # For streamed blocks the offloader allocates one flat buffer per
        # GPU ring slot. Resident blocks use independent projection weights.
        for i in range(28 - storage["streamed_blocks"]):
            for name, (out_dim, in_dim) in shapes.items():
                if precision == "refined_int4":
                    size = out_dim * in_dim // 2 + 2 * out_dim * (in_dim // 64)
                else:
                    size = out_dim * in_dim * (2 if precision == "bf16" else 1)
                card.allocate(("resident", i, name), size)
        for slot in range(storage["ring_slots"]):
            card.allocate(("ring", slot), block_bytes)

    card = SimulatedCard(expandable=expandable)
    allocate_weights(card)
    assert card.allocated == round(storage["gpu_main_weights_gib"] * GB)
    assert card.reserved >= card.allocated
    # The allocator's modeled reservation, rather than payload alone, is
    # the exact threshold for this allocation trace on a fresh simulated card.
    limit = card.peak_reserved
    fitting = SimulatedCard(limit, expandable=expandable)
    allocate_weights(fitting)
    assert fitting.peak_reserved == limit
    with pytest.raises(SimulatedOOM):
        allocate_weights(SimulatedCard(limit - 1, expandable=expandable))
    # A synthetic temporary workspace must overlap the resident weights.
    # This is intentionally not a calibrated training workspace.
    card.reset_peaks()
    card.allocate("synthetic_workspace", GB)
    assert card.peak_allocated == round(storage["gpu_main_weights_gib"] * GB) + GB
    card.release("synthetic_workspace")
    assert card.allocated == round(storage["gpu_main_weights_gib"] * GB)


def test_krea2_no_hidden_device_allowance_and_single_configured_margin():
    from fizgig.families.hardware_plan import (krea2_estimated_candidates, assess, Budget,
        REPLAY_RESERVED_ANCHOR_GIB, REPLAY_DEVICE_ALLOWANCE_GIB, REPLAY_HOST_MARGIN_GIB, REPLAY_ANCHOR_MP)
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144),
              "attn.wv": (1536,6144), "attn.gate": (6144,6144),
              "attn.wo": (6144,6144), "mlp.up": (16384,6144),
              "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    inventory = [(f"blocks.{i}.{name}", shape) for i in range(28) for name,shape in shapes.items()]
    assert REPLAY_DEVICE_ALLOWANCE_GIB == 0.
    for trial in (False, True):
        candidates = krea2_estimated_candidates(inventory, 24.48, REPLAY_ANCHOR_MP,
            native_peak=lambda n: None, refined_available=True, swaps=(26,),
            host_available_gib=48., host_total_gib=64., calibrated_replay=trial, previews=True)
        for c in candidates:
            assert c.peaks[1].gpu_gib == pytest.approx(REPLAY_RESERVED_ANCHOR_GIB[c.precision])
            assert c.peaks[2].gpu_gib == pytest.approx(c.peaks[1].gpu_gib+1.)
            required = c.peaks[2].gpu_gib + .3
            assert assess(c, Budget(required+.01,48.,.3,REPLAY_HOST_MARGIN_GIB)).status == "fits"
            assert assess(c, Budget(required-.01,48.,.3,REPLAY_HOST_MARGIN_GIB)).status == "no_fit"
            assert assess(c, Budget(required+.01,1.,.3,REPLAY_HOST_MARGIN_GIB)).status == "no_fit"


def test_matched_refined_anchor_is_limited_to_observed_layout_and_keeps_phase_costs():
    from fizgig.families.hardware_plan import krea2_estimated_candidates
    shapes = {"attn.wq": (6144,6144), "attn.wk": (1536,6144), "attn.wv": (1536,6144),
              "attn.gate": (6144,6144), "attn.wo": (6144,6144), "mlp.up": (16384,6144),
              "mlp.gate": (16384,6144), "mlp.down": (6144,16384)}
    inventory = [(f"blocks.{i}.{name}", shape) for i in range(28) for name,shape in shapes.items()]
    kwargs = dict(native_peak=lambda n: 13., swaps=(25,26), refined_available=True,
        previews=True, optimizer_growth_gib=1.4, selective_gpu_gib=.05,
        host_available_gib=48., host_total_gib=64.)
    base = krea2_estimated_candidates(inventory,24.48,1.,**kwargs)
    adjusted = krea2_estimated_candidates(inventory,24.48,1.,matched_refined_26=True,**kwargs)
    for before, after in zip(base,adjusted):
        if (after.precision,after.swap) == ("refined_int4",26):
            assert after.peaks[1].gpu_gib < before.peaks[1].gpu_gib
            assert after.peaks[2].gpu_gib == pytest.approx(after.peaks[1].gpu_gib+1.)
            assert [p.host_gib for p in after.peaks] == [p.host_gib for p in before.peaks]
        else:
            assert after == before
    standard = krea2_estimated_candidates(inventory,24.48,1.,global_replay=False,**kwargs)
    assert standard == krea2_estimated_candidates(inventory,24.48,1.,global_replay=False,
        matched_refined_26=True,**kwargs)


def test_runtime_memory_estimates_including_storage_are_advisory_but_layout_is_not():
    from fizgig.families.hardware_plan import enforce_launch_assessment
    plan = dict(precision="refined_int4", swap=26, total_gb=12.91, free_gb=10.8,
                host_fit=True, fits=False, auto_no_fit=True, provisional=True, reason="estimated shortfall")
    assert enforce_launch_assessment(plan, advisory_estimates=True) == "estimate_warning"
    assert enforce_launch_assessment(dict(plan, host_fit=False), advisory_estimates=True) == "estimate_warning"
    assert enforce_launch_assessment(dict(plan, total_gb=None, free_gb=None), advisory_estimates=True) == "estimate_warning"
    assert enforce_launch_assessment(dict(plan, fits=True, auto_no_fit=False), advisory_estimates=True) == "estimated_fit"
    for change in (dict(gpu_storage_fit=False), dict(host_storage_fit=False)):
        assert enforce_launch_assessment({**plan, **change}, advisory_estimates=True) == "estimate_warning"
        with pytest.raises(RuntimeError, match="Memory preflight"):
            enforce_launch_assessment({**plan, **change})
    for change in (dict(eligibility_reason="incompatible"), dict(optimizer_unqualified=True),
                   dict(swap=-1), dict(precision="auto")):
        with pytest.raises(RuntimeError, match="Memory preflight"):
            enforce_launch_assessment({**plan, **change}, advisory_estimates=True)
