"""Hardware-budget candidate selection, independent of CUDA and the UI.

Inputs are incremental peak GiB above the same pre-launch memory snapshot,
not total system usage or allocator-reserved bytes. Each phase must account
for all live allocations in that phase; peaks across phases are not summed.
This module does not generate calibration estimates or enable a precision.
"""
from dataclasses import dataclass
import math

PHASES = ("load", "train", "preview")


@dataclass(frozen=True)
class PhasePeak:
    gpu_gib: float
    host_gib: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in (self.gpu_gib, self.host_gib)):
            raise ValueError("invalid phase memory estimate")


@dataclass(frozen=True)
class Candidate:
    precision: str
    swap: int
    peaks: tuple[PhasePeak, ...] | None
    unavailable: str = ""
    step_seconds: float | None = None
    timing_group: str = ""

    def __post_init__(self):
        if not self.precision or type(self.swap) is not int or self.swap < 0:
            raise ValueError("invalid precision or swap count")
        if self.peaks is not None and len(self.peaks) != len(PHASES):
            raise ValueError("load, train and preview estimates required")
        if self.step_seconds is not None and (
            not math.isfinite(self.step_seconds) or self.step_seconds <= 0
        ):
            raise ValueError("invalid timing estimate")


@dataclass(frozen=True)
class Budget:
    gpu_free_gib: float | None
    host_available_gib: float | None
    gpu_margin_gib: float
    host_margin_gib: float

    def __post_init__(self):
        for v in (self.gpu_free_gib, self.host_available_gib):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError("invalid available memory")
        if any(not math.isfinite(v) or v < 0
               for v in (self.gpu_margin_gib, self.host_margin_gib)):
            raise ValueError("invalid memory margin")


@dataclass(frozen=True)
class Assessment:
    candidate: Candidate
    status: str
    reason: str
    gpu_peak_gib: float | None = None
    host_peak_gib: float | None = None


def assess(candidate, budget):
    if candidate.unavailable:
        return Assessment(candidate, "unavailable", candidate.unavailable)
    if candidate.peaks is None:
        return Assessment(candidate, "unknown", "Phase memory estimates unavailable")
    gpu = max(p.gpu_gib for p in candidate.peaks)
    host = max(p.host_gib for p in candidate.peaks)
    failures = []
    for label, peak, free, margin in (
        ("VRAM", gpu, budget.gpu_free_gib, budget.gpu_margin_gib),
        ("system RAM", host, budget.host_available_gib, budget.host_margin_gib),
    ):
        if free is not None and peak + margin > free:
            failures.append(f"{label}: needs {peak + margin:.2f} GiB including margin; {free:.2f} GiB available")
    if failures:
        return Assessment(candidate, "no_fit", "; ".join(failures), gpu, host)
    if budget.gpu_free_gib is None or budget.host_available_gib is None:
        return Assessment(candidate, "unknown", "Live memory availability unavailable", gpu, host)
    return Assessment(candidate, "fits", "Fits both estimated memory budgets", gpu, host)


def choose(candidates, budget, *, precision="auto", swap=-1,
           preferred=("int8", "bf16", "refined_int4", "nf4", "hqq")):
    """Return (selected assessment or None, all matching assessments).

    Respect explicit overrides. No automatic fallback to a different training
    base on manual selection. Compare timings only if every fitting candidate
    has a prediction from the same calibrated hardware/workload group.
    Otherwise use stable precision preference, then fewer swaps, not an
    invented performance ranking across GPU architectures.
    """
    if type(swap) is not int or swap < -1:
        raise ValueError("invalid swap override")
    matching = tuple(c for c in candidates if
                     (precision == "auto" or c.precision == precision)
                     and (swap == -1 or c.swap == swap))
    identities = {(c.precision, c.swap) for c in matching}
    if len(identities) != len(matching):
        raise ValueError("duplicate planner candidates")
    assessments = tuple(assess(c, budget) for c in matching)
    fitting = [a for a in assessments if a.status == "fits"]
    if not fitting:
        return None, assessments
    groups = {a.candidate.timing_group for a in fitting}
    comparable = (len(groups) == 1 and "" not in groups
                  and all(a.candidate.step_seconds is not None for a in fitting))
    order = {p: i for i, p in enumerate(preferred)}

    def stable(a):
        c = a.candidate
        return (order.get(c.precision, len(order)), c.precision, c.swap)

    if comparable:
        # Ignore sub-2% timing differences; this is a policy tolerance,
        # not a statistical confidence interval.
        best = min(a.candidate.step_seconds for a in fitting)
        tied = [a for a in fitting if a.candidate.step_seconds <= best * 1.02]
        chosen = min(tied, key=stable)
    else:
        chosen = min(fitting, key=stable)
    return chosen, assessments

def host_memory_snapshot(*, virtual_memory=None, container_limit=None):
    """Live physical host RAM, respecting a pod's smaller cgroup budget.

    Both values are GiB; available is not swap/pagefile capacity. No CUDA
    context is initialized. Missing telemetry stays unknown, not zero.
    Callers may inject providers for CPU tests.
    """
    unknown = {"host_total_gib": None, "host_available_gib": None}
    try:
        if virtual_memory is None:
            import psutil
            virtual_memory = psutil.virtual_memory
        if container_limit is None:
            from fizgig.utils.container_ram import container_ram
            container_limit = container_ram
        vm = virtual_memory()
        total, available = int(vm.total), int(vm.available)
        limit = container_limit()
        if limit is not None:
            total = min(total, int(limit[0]))
            available = min(available, int(limit[1]))
        if total <= 0 or available < 0:
            return unknown
        return {"host_total_gib": total / 2**30,
                "host_available_gib": min(total, available) / 2**30}
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError, OverflowError):
        return unknown

