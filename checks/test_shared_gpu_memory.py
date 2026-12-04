"""CPU regressions for WDDM telemetry and opt-in phase timing."""
from types import SimpleNamespace
from fizgig.utils.shared_gpu_memory import parse_shared_bytes
from fizgig.training import phase_timing


def test_shared_memory_counts_adapter_values_not_total_twice():
    hdr = r'"(PDH-CSV 4.0)","\\PC\GPU Adapter Memory(luid_a)\Shared Usage","\\PC\GPU Adapter Memory(luid_b)\Shared Usage"'
    assert parse_shared_bytes(hdr + '\n"date","100","200"\nThe command completed successfully.') == 300
    assert parse_shared_bytes(hdr + '\n"date","0","0"') == 0
    assert parse_shared_bytes(hdr + '\n"date","100","NaN"') is None
    assert parse_shared_bytes(hdr + '\n"date","100","-1"') is None
    assert parse_shared_bytes(hdr + '\n"date","100",""') is None
    assert parse_shared_bytes("counter unavailable") is None
    hdr += r',"\\PC\GPU Adapter Memory(_Total)\Shared Usage"'
    assert parse_shared_bytes(hdr + '\n"date","100","200","300"') == 300


def test_phase_timing_is_bounded_and_off_by_default(monkeypatch):
    monkeypatch.delenv("FIZGIG_PHASE_TIMING", raising=False)
    assert phase_timing.requested_steps() == 0
    monkeypatch.setenv("FIZGIG_PHASE_TIMING","1")
    monkeypatch.setenv("FIZGIG_PHASE_TIMING_STEPS","bad")
    assert phase_timing.requested_steps() == 20
    monkeypatch.setenv("FIZGIG_PHASE_TIMING_STEPS","10000")
    assert phase_timing.requested_steps() == 1000
    assert phase_timing.begin(SimpleNamespace(type="cpu"), True) is None


def test_phase_marks_partition_wall_time():
    stamps = iter([0., 2., 5., 6.])
    syncs = []
    cuda = SimpleNamespace(synchronize=lambda dev: syncs.append(dev))
    timer = phase_timing.PhaseTimer("fake", cuda, clock=lambda: next(stamps))
    timer.mark("forward_prepare")
    timer.mark("backward_replay")
    timer.mark("update")
    phases, nested = timer.report()
    assert phases == {"forward_prepare": 2., "backward_replay": 3., "update": 1.}
    assert nested == {} and syncs == ["fake"]*4
