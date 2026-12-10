"""Hardware-budget candidate selection, independent of CUDA and the UI.

Inputs are incremental peak GiB above the same pre-launch memory snapshot,
not total system usage or allocator-reserved bytes. Each phase must account
for all live allocations in that phase; peaks across phases are not summed.
This module does not generate calibration estimates or enable a precision.
"""
from dataclasses import dataclass
import math
import os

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
    native_load_mode: str | None = None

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
        # Prefer a balanced residual budget when measured speeds are effectively tied.
        # Normalize by usable capacity, so neither a large host nor a large GPU
        # hides a near-exhausted other resource.
        def headroom(a):
            gpu_budget = budget.gpu_free_gib - budget.gpu_margin_gib
            host_budget = budget.host_available_gib - budget.host_margin_gib
            gpu = (gpu_budget - a.gpu_peak_gib) / max(gpu_budget, 1e-12)
            host = (host_budget - a.host_peak_gib) / max(host_budget, 1e-12)
            return (-min(gpu, host), -(gpu + host), *stable(a))
        chosen = min(tied, key=headroom)
    else:
        # In the absence of comparable timing, retain stable native preference.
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

def krea2_replay_storage(inventory, precision, swap, megapixels, pictures=1):
    """Exact main-block weight storage plus modeled CPU replay snapshots.

    The H2D offloader preserves classic VRAM residency by streaming
    swap+ring slots, normally with a two-slot GPU ring. Experimental ring
    overrides must also be charged to the host budget. All values are GiB. These are
    component estimates, NOT complete load/train/preview peaks; they omit
    auxiliary weights, allocator and CUDA overhead, dataset and encoder/VAE,
    optimizer tensors and OS/pagefile effects.
    """
    if (precision not in ("bf16", "int8", "refined_int4")
            or type(swap) is not int or not 0 <= swap <= 26
            or type(pictures) is not int or pictures < 1 or not math.isfinite(megapixels) or megapixels <= 0
            or not inventory):
        return None
    names = {"attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo",
             "mlp.up", "mlp.gate", "mlp.down"}
    blocks = {i: {} for i in range(28)}
    for name, shape in inventory:
        prefix, sep, tail = name.partition(".")
        index, sep2, module = tail.partition(".")
        if (prefix != "blocks" or not sep or not sep2 or not index.isdigit()
                or int(index) not in blocks or module not in names
                or module in blocks[int(index)] or len(shape) != 2
                or any(type(v) is not int or v <= 0 for v in shape)):
            return None
        blocks[int(index)][module] = tuple(shape)
    first = blocks[0]
    if set(first) != names or any(b != first for b in blocks.values()):
        return None
    if precision == "refined_int4" and any(n % 64 for m, n in first.values()):
        return None
    def size(shape):
        m, n = shape
        if precision == "refined_int4":
            return m*n//2 + 2*m*(n//64)
        return m*n*(2 if precision == "bf16" else 1)
    # All real Krea2 projections have 256-byte-aligned storage. For a
    # synthetic inventory, count padding conservatively in the component.
    block = sum((size(shape) + 255)//256*256 for shape in first.values())
    # Match make_block_swap_offloader's training-only environment override.
    # Extra ring slots replace resident device blocks, but require additional
    # CPU masters and potentially additional pinned staging allocations.
    requested_ring = 2
    try:
        override = int(os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING", "2"))
        if 2 <= override <= 4:
            requested_ring = override
    except ValueError:
        pass
    ring = min(requested_ring, 28-swap) if swap else 0
    streamed = min(28, swap+ring) if swap else 0
    master = streamed*block
    # Model snapshots: 28 block inputs + final hidden, padded to 256 tokens.
    # Pixel area alone is approximate until actual bucket/token census exists.
    tokens = math.ceil((megapixels*1e6/256 + 512)/256)*256
    replay = pictures*29*tokens*6144*2
    return {
        "main_weights_gib": 28*block/2**30,
        "gpu_main_weights_gib": (28-swap)*block/2**30,
        "host_masters_gib": master/2**30,
        "host_staging_max_gib": ring*block/2**30,
        "host_replay_modeled_gib": replay/2**30,
        "streamed_blocks": streamed,
        "ring_slots": ring,
    }

def storage_shortfalls(components, gpu_free_gib, host_available_gib):
    """Only exact persistent weight storage is a hard lower bound.

    The staging pool is a maximum, and replay bytes are modeled, so neither
    may be treated as an observed minimum. Unknown availability never
    becomes a pass or a fabricated total peak.
    """
    if not components:
        return {}
    out = {}
    for label, key, available in (
        ("VRAM", "gpu_main_weights_gib", gpu_free_gib),
        ("system RAM", "host_masters_gib", host_available_gib),
    ):
        required = components.get(key)
        if (required is not None and available is not None
                and math.isfinite(required) and math.isfinite(available)
                and required > available):
            out[label] = (required, available)
    return out


def enforce_launch_assessment(plan, *, qualification=False, require_auto_budget=False,
                              manual_vram=False, advisory_estimates=False):
    """Reject a known budget shortfall, without calling an unknown peak a fit.

    Qualification is explicitly allowed to collect missing peak evidence.
    Launch callers may opt into advisory estimates for resolved configurations.
    A modeled phase peak or unknown budget is not a proven capacity failure.
    In advisory launch mode even a storage estimate is a warning: current
    free memory is not an allocation attempt. Incompatible settings and
    unresolved layouts remain hard errors. Strict assessment remains available.
    """
    if plan.get("eligibility_reason"):
        raise RuntimeError("Memory preflight: " + plan["eligibility_reason"])
    if plan.get("optimizer_unqualified"):
        raise RuntimeError("Memory preflight: Refined INT4 optimizer has no supported LoRA memory model")
    total, free = plan.get("total_gb"), plan.get("free_gb")
    if advisory_estimates:
        if not plan.get("precision") or plan.get("precision") == "auto" or type(plan.get("swap")) is not int or plan["swap"] < 0:
            raise RuntimeError("Memory preflight: compatible precision/block swap could not be resolved")
        if (plan.get("fits") and plan.get("gpu_storage_fit") is not False
                and plan.get("host_storage_fit") is not False and plan.get("host_fit") is not False):
            return "estimated_fit"
        return "estimate_warning"
    if plan.get("gpu_storage_fit") is False or plan.get("host_storage_fit") is False:
        raise RuntimeError("Memory preflight: " + plan["reason"])
    if plan.get("host_fit") is False:
        raise RuntimeError("Memory preflight: " + plan["reason"])
    manual = (manual_vram and not require_auto_budget and not plan.get("auto_no_fit")
              and plan.get("manual_vram_advisory") is True)
    if manual and total is not None and free is not None and total > free:
        return "manual_vram_warning"
    if (plan.get("exact_targets") or require_auto_budget or plan.get("auto_no_fit")) and total is not None and free is not None and total > free:
        raise RuntimeError(f"Memory preflight: estimated {total:.2f} GiB VRAM including margin; "
                           f"only {free:.2f} GiB free. Reduce workload or free memory.")
    if require_auto_budget and (total is None or free is None or plan.get("auto_no_fit")):
        raise RuntimeError("Memory preflight: Auto requires a known fitting GPU budget")
    if plan.get("precision") == "refined_int4" and not qualification:
        if not plan.get("fits") or plan.get("host_fit") is not True:
            raise RuntimeError("Refined INT4 Auto requires qualified GPU and host peak estimates")
    return "estimated_fit" if plan.get("fits") else "unknown"



# Provisional model: Phase 13/15/16 4070 Ti training reserved peaks, exact
# packed main-block bytes, legacy native family estimates, and explicit
# engineering allowances. Not measured full-phase or dedicated-GPU peaks.
# The Phase 15 26-swap rank32/1 MP reserved observation was 7916 MiB native
# and 7826 MiB refined. Device headroom is the configured GPU margin, not
# an unconditional extra allocation on top of these anchors.
REPLAY_RESERVED_ANCHOR_GIB = {"int8": 7916/1024, "refined_int4": 7826/1024}
# Phase 15 completed rank64/1024 and rank32/1248 observations (reserved MiB).
REPLAY_R64_RESERVED_MIB = {"int8": 9174, "refined_int4": 9022}
REPLAY_1248_RESERVED_MIB = {"int8": 8170, "refined_int4": 8472}
REPLAY_ANCHOR_MP = 1024**2/1e6
REPLAY_RESOLUTION_SLOPE = {
    p: max(1.5, (m/1024 - REPLAY_RESERVED_ANCHOR_GIB[p]) / (1248**2/1e6 - REPLAY_ANCHOR_MP))
    for p, m in REPLAY_1248_RESERVED_MIB.items()
}


def replay_workload_growth(precision, rank, megapixels, adjustment_gib):
    """Provisional rank/area extrapolation, not measured peak guarantees.
    Use the larger of empirical rank growth and the Matrix planner's actual
    optimizer/LoRA delta. Below the anchor, credit only the smaller observed
    positive resolution slope (not the conservative high-resolution slope).
    """
    rank_delta = (REPLAY_R64_RESERVED_MIB[precision]/1024 - REPLAY_RESERVED_ANCHOR_GIB[precision])
    rank_growth = max(0., (rank-32)/32)*rank_delta
    area_delta = megapixels - REPLAY_ANCHOR_MP
    observed_slope = max(0., (REPLAY_1248_RESERVED_MIB[precision]/1024 -
        REPLAY_RESERVED_ANCHOR_GIB[precision]) / (1248**2/1e6 - REPLAY_ANCHOR_MP))
    slope = REPLAY_RESOLUTION_SLOPE[precision] if area_delta >= 0 else min(observed_slope, REPLAY_RESOLUTION_SLOPE[precision])
    resolution_growth = area_delta * slope
    return max(0., adjustment_gib, rank_growth), resolution_growth
def replay_precision_delta(inventory, swap, megapixels, rank):
    """Provisional refined-minus-native training peak delta, not a device peak.

    Use matched allocator-reserved observations at 26 swaps, then the exact
    change in resident main-block bytes relative to that anchor. Rank and
    resolution differences are bounded to the observed Phase 15 range;
    no extra savings are credited for extrapolated rank/resolution changes.
    Phase 13 at 22 swaps observed about -743 MiB allocated (native arm
    guard-stopped; not reserved or dedicated memory); the
    exact-byte extrapolation is approximate, not a calibrated device peak.
    """
    native = krea2_replay_storage(inventory, "int8", swap, megapixels)
    packed = krea2_replay_storage(inventory, "refined_int4", swap, megapixels)
    native_anchor = krea2_replay_storage(inventory, "int8", 26, megapixels)
    packed_anchor = krea2_replay_storage(inventory, "refined_int4", 26, megapixels)
    if any(x is None for x in (native, packed, native_anchor, packed_anchor)):
        return None
    key = "gpu_main_weights_gib"
    anchor_delta = REPLAY_RESERVED_ANCHOR_GIB["refined_int4"] - REPLAY_RESERVED_ANCHOR_GIB["int8"]
    rank_delta = (REPLAY_R64_RESERVED_MIB["refined_int4"] - REPLAY_R64_RESERVED_MIB["int8"])/1024
    area_delta = (REPLAY_1248_RESERVED_MIB["refined_int4"] - REPLAY_1248_RESERVED_MIB["int8"])/1024
    rank_fraction = min(1., max(0., (rank-32)/32))
    area_fraction = min(1., max(0., (megapixels-REPLAY_ANCHOR_MP)/(1248**2/1e6-REPLAY_ANCHOR_MP)))
    return (anchor_delta + (packed[key]-packed_anchor[key]) - (native[key]-native_anchor[key])
            + rank_fraction*(rank_delta-anchor_delta) + area_fraction*(area_delta-anchor_delta))


# Keep this field for planner payload compatibility. The configured GPU
# margin is the only generic device headroom; specific modeled overheads
# (previews, optimizer, batch and experimental runtime) remain separate.
REPLAY_DEVICE_ALLOWANCE_GIB = 0.0
REPLAY_HOST_ALLOWANCE_GIB = 8.0
REPLAY_HOST_MARGIN_GIB = 2.0


def krea2_estimated_candidates(inventory, raw_gib, megapixels, *, native_peak,
                               swaps=range(27), refined_available=False,
                               adjustment_gib=0., previews=False, host_available_gib=None,
                               host_total_gib=None, direct_pin=False, preview_mp=1., rank=32, history_gib=0.,
                               global_replay=True, optimizer_growth_gib=0.,
                               selective_host_gib=0., selective_gpu_gib=0.,
                               refined_native_peak=None, history_by_precision=None,
                               calibrated_replay=False, pictures=1, batch_extra_gib=0., ema_host_gib=0.,
                               matched_refined_26=False, replay_anchor_model=False, phase_model=None):
    """Provisional joint planner for ordinary replay, including higher rank/MP.

    The measured anchor is at 26 swaps, not a zero-swap calibration.
    Extrapolate with exact resident main-block bytes, never shared GPU RAM.
    Host estimates include masters, ring staging, replay, non-main weights
    and an explicit allowance for load/cache/runtime overhead. Native full
    RAW loading can use more RAM than its streamed path; budget the full
    RAW load separately. These estimates are deliberately conservative and
    are not validated peak guarantees on other hardware.
    """
    if (not all(math.isfinite(v) for v in (raw_gib, rank, megapixels, adjustment_gib, history_gib, preview_mp,
                                                optimizer_growth_gib, selective_host_gib, selective_gpu_gib, ema_host_gib))
            or raw_gib <= 0 or rank < 1 or megapixels <= 0 or preview_mp <= 0
            or type(pictures) is not int or pictures < 1
            or not math.isfinite(batch_extra_gib) or batch_extra_gib < 0
            or (pictures > 1 and batch_extra_gib <= 0)):
        return ()
    native_full = krea2_replay_storage(inventory, "int8", 26, megapixels)
    if native_full is None:
        return ()
    aux = max(0., raw_gib - 2*native_full["main_weights_gib"])
    # Preview workload is independent of the training resolution.
    preview_growth = max(0., preview_mp - 1.) if previews else 0.
    candidates = []
    for p in ("int8", "refined_int4"):
        if p == "refined_int4" and not refined_available:
            continue
        adjustment, resolution_growth = replay_workload_growth(p, rank, megapixels, adjustment_gib)
        if not global_replay:
            # Standard has no paired low-resolution replay calibration.
            resolution_growth = max(0., resolution_growth)
        # Signed optimizer deltas are relative to the measured Muon-ME anchor.
        adjustment += optimizer_growth_gib if replay_anchor_model and global_replay and pictures == 1 else max(0., optimizer_growth_gib)
        host_adjustment = max(0., adjustment)
        anchor = krea2_replay_storage(inventory, p, 26, megapixels)
        if anchor is None:
            continue
        for n in swaps:
            c = krea2_replay_storage(inventory, p, n, megapixels, pictures)
            if c is None:
                continue
            history = max(0., (history_by_precision or {}).get((p, n), (history_by_precision or {}).get(p, history_gib)))
            # The calibrated recipe may omit the legacy floor below; neither
            # path adds an arbitrary device reserve to the measured anchor.
            gpu = (REPLAY_RESERVED_ANCHOR_GIB[p] + REPLAY_DEVICE_ALLOWANCE_GIB
                   + c["gpu_main_weights_gib"] - anchor["gpu_main_weights_gib"]
                   + adjustment + resolution_growth + batch_extra_gib)
            if not global_replay:
                # Standard retains checkpoint boundaries on device rather than
                # Global Replay's CPU snapshots. The replay anchor is not a
                # Standard measurement. Charge modeled boundary storage and
                # keep the legacy native training estimate as a floor.
                gpu += c["host_replay_modeled_gib"]
            legacy = (refined_native_peak(n) if p == "refined_int4" and refined_native_peak is not None
                      else native_peak(n))
            # A matching Refined INT4 26-swap replay observation supports
            # the replay anchor, not an unrelated legacy native floor. Never
            # extend this exception to a different precision or layout.
            anchor_only = global_replay and pictures == 1 and (
                replay_anchor_model or calibrated_replay or (matched_refined_26 and p == "refined_int4" and n == 26))
            if legacy is not None and not anchor_only:
                if p == "int8" or not global_replay:
                    if p == "refined_int4" and not global_replay:
                        relative = replay_precision_delta(inventory, n, megapixels, rank)
                        legacy += max(0., relative or 0.)
                    gpu = max(gpu, legacy)
                else:
                    relative = replay_precision_delta(inventory, n, megapixels, rank)
                    if relative is not None:
                        # Compare against the same native baseline with a
                        # matched precision delta. Never lower the existing
                        # conservative packed anchor or Standard floor.
                        gpu = max(gpu, legacy + relative)
            # Preview overhead is an estimate, not a measured packed peak.
            gpu = max(gpu, c["gpu_main_weights_gib"]) + max(0., selective_gpu_gib) + history
            # Keep the existing preview allowance even on CPU-decode cards:
            # denoising and transitions still need device memory.
            preview_gpu = gpu + (1.0 + 4.*preview_growth if previews else 0.)
            host_train = (c["host_masters_gib"] + c["host_staging_max_gib"]
                          + (c["host_replay_modeled_gib"] if global_replay else 0.) + aux
                          + REPLAY_HOST_ALLOWANCE_GIB + host_adjustment + max(0., selective_host_gib) + max(0., ema_host_gib))
            # Loader builds a CPU model before moving unswapped blocks.
            # Native can stream RAW on low RAM; include the RAW full-load
            # estimate only when modeling that optional path separately.
            host_load = (c["main_weights_gib"] + c["host_staging_max_gib"]
                         + aux + REPLAY_HOST_ALLOWANCE_GIB + host_adjustment)
            native_load_mode = None
            if p == "int8":
                # The loader's 6 decimal GB headroom is not the planner's
                # additional host margin. Prefer full only when BOTH fit.
                # Otherwise retain the streaming option even as free RAM rises.
                full_load = raw_gib + 6e9/2**30
                native_load_mode = "stream"
                if host_available_gib is not None and full_load + REPLAY_HOST_MARGIN_GIB <= host_available_gib:
                    host_load = max(host_load, full_load)
                    native_load_mode = "full"
            if n and host_total_gib is not None:
                # The actual offloader reserves at least 6 GiB or 15% of
                # installed RAM before allocating even a staged transfer.
                # On large hosts with little free RAM, reflect that guard.
                reserve = max(6., host_total_gib*.15)
                host_load = max(host_load, c["main_weights_gib"] + aux + reserve
                                + c["main_weights_gib"]/28 + c["host_staging_max_gib"])
            if direct_pin and n and host_available_gib is not None and host_total_gib is not None:
                # The offloader preallocates pinned masters while original
                # CPU weights still exist, but only when its own reserve fits.
                # Account for that optional transient; staged fallback does not
                # duplicate every master.
                existing = c["main_weights_gib"] + aux
                duplicate = existing + c["host_masters_gib"]
                reserve = max(6., host_total_gib*.15)
                if duplicate + reserve + c["main_weights_gib"]/28 <= host_available_gib:
                    host_load = max(host_load, duplicate + REPLAY_HOST_ALLOWANCE_GIB + host_adjustment)
            host_preview = host_train
            if previews:
                # Small-card decode may park the DiT and optimizer tensors on
                # CPU. Charge the full main-weight footprint, not only masters.
                host_preview = max(host_train, c["main_weights_gib"] + aux
                                   + REPLAY_HOST_ALLOWANCE_GIB + host_adjustment + max(0., selective_host_gib) + max(0., ema_host_gib))
                host_preview += 1. + 2.*preview_growth
            measured = phase_model(p, n, c, anchor) if phase_model is not None else None
            load_gpu = gpu
            if measured is not None:
                # Apply history to this candidate once. These phase budgets
                # already include their independently derived allowances.
                load_gpu = measured["load"] + history
                gpu = measured["train"] + history
                preview_gpu = measured["preview"] + history if previews else 0.
            candidates.append(Candidate(p, n, (
                PhasePeak(load_gpu, host_load), PhasePeak(gpu, host_train),
                PhasePeak(preview_gpu, host_preview)), native_load_mode=native_load_mode))
    return tuple(candidates)


def choose_replay_estimate(candidates, budget, *, precision="auto", swap=-1,
                           pressure_trial=False):
    """Prefer native for the requested workload, unless memory is tight.

    The pressure policy is independent of the calibrated legacy-floor exception.
    Candidates must already include the requested rank, resolution, optimizer,
    replay and preview costs. Search all permitted native layouts before
    selecting packed weights for additional capacity; fewer swaps alone are
    not a reason to change precision. These pressure thresholds are policy,
    not measured speed or spill predictions. Never credit shared GPU RAM,
    relax either launch budget or change an explicit precision/swap.
    """
    selected, results = choose(candidates, budget, precision=precision, swap=swap,
                               preferred=("int8", "refined_int4"))
    if (not pressure_trial or precision != "auto" or selected is None
            or selected.candidate.precision != "int8"):
        return selected, results

    def spare(a):
        return (budget.gpu_free_gib - budget.gpu_margin_gib - a.gpu_peak_gib,
                budget.host_available_gib - budget.host_margin_gib - a.host_peak_gib)

    gpu, host = spare(selected)
    if gpu >= .5 and host >= 2.:
        return selected, results

    # First try to retain native precision with a healthier swap layout.
    # A move to packed weights is useful only if it resolves the pressure.
    healthy = [a for a in results if a.status == "fits"
               and spare(a)[0] >= .5 and spare(a)[1] >= 2.]
    if healthy:
        selected = min(healthy, key=lambda a: (
            a.candidate.precision != "int8", a.candidate.swap))
    return selected, results
