"""Research-only Vesper-ME integration contracts.

Round 13 source is the exact user-installed compact optimizer from the matrix
closeout, not a reimplementation. Existing LoRA-TSD and Astra defaults remain.
"""
import hashlib
import importlib
import json
import math
from pathlib import Path

SOURCE_SHA256 = "7cfe16e9ec3915813c9b16fed2a75e1d0629b066b42a62f4d4bdd0c670e2fe3c"
SOURCE_NAME = "lora_tsd_r13_compact"
LEGACY_BLOB = "481f974d24df96354130683beda7c0e86daa4937"
LEGACY = "vesper-legacy-effective"
FULL = "vesper-compact-full"
REFERENCE = "vesper-compact-effective"
FAST = "vesper-fast-effective"
CASES = (LEGACY, FULL, REFERENCE, FAST)
COMPACT_CASES = (FULL, REFERENCE, FAST)
EPOCHS = 6
SHORT_MIN_UPDATES = 33


def resolved_epochs(steps_per_epoch, short=False):
    if type(steps_per_epoch) is not int or steps_per_epoch < 1:
        raise ValueError("Vesper requires actual training batches")
    return max(1, math.ceil(SHORT_MIN_UPDATES / steps_per_epoch)) if short else EPOCHS

COMPACT_ARGS = ("magnitude_scale=3 balance=False max_delta_norm=0.1 ball_iters=1 "
                "tangent_lr_scale=2 budget=snr_inv tangent_clip=1.0 research_r13=compact")

def verify_sources():
    folder = Path(__file__).parent
    path = folder / (SOURCE_NAME + ".py")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Vesper requires the exact compact Round 13 file from your completed ME closeout. "
                         "Copy lora_tsd_r13_compact.py into src/fizgig/training; SHA256 must match.")
    old = (folder / "lora_tsd_legacy.py").read_bytes().replace(b"\r\n", b"\n")
    blob = hashlib.sha1(b"blob " + str(len(old)).encode() + b"\0" + old).hexdigest()
    if blob != LEGACY_BLOB:
        raise ValueError("Vesper historical LoRA-TSD control source changed.")
    return path

def load_compact():
    verify_sources()
    return importlib.import_module("fizgig.training." + SOURCE_NAME).LoRATSD

def shadow_gate(rows, expected_probes=(8,16,24)):
    """Only real, complete, same-input probes qualify the accelerated path."""
    probes = [r["selective_probe"]["speed_shadow"] for r in rows
              if r.get("selective_probe", {}).get("speed_shadow")]
    parity = (bool(expected_probes) and [p["step"] for p in probes] == list(expected_probes)
              and all(p["pairs"] == 224 and len(p["blocks"]) == 28
                      and p["valid_reference_blocks"] > 0
                      and not p["invalid_pairs"] and not p["pair_mismatches"]
                      and 0 <= p["fallbacks"] <= p["pairs"]
                      and p["mask_match"]
                      and p.get("reference_active") == p.get("candidate_active")
                      and bool(p.get("reference_active"))
                      and all(b["matched"] and not b["missing"] for b in p["blocks"].values())
                      for p in probes))
    ref = sum(p["reference_pair_seconds"] for p in probes)
    fast = sum(p["candidate_pair_seconds"] for p in probes)
    total_pairs = sum(p["pairs"] for p in probes)
    fallbacks = sum(p["fallbacks"] for p in probes)
    return {"passed": bool(parity), "has_fast_path": 0 <= fallbacks < total_pairs, "probes": len(probes),
            "pairs": sum(p["pairs"] for p in probes),
            "fallbacks": sum(p["fallbacks"] for p in probes),
            "reference_pair_seconds": ref, "candidate_pair_seconds": fast,
            "pair_speedup": ref / fast if fast > 0 else None}

def _complete(a, case, count, contract):
    rows = a.get("steps", [])
    return (a.get("case") == case and a.get("status") == "measured"
            and a.get("dataset_contract") == contract and bool(a.get("initial_fingerprint"))
            and len(rows) == count and [r.get("update") for r in rows] == list(range(1, count+1))
            and all(r.get("inactive_state_unchanged") is True and r.get("input_hash")
                    and isinstance(r.get("norm"), (float,int)) and math.isfinite(r["norm"])
                    and r["norm"] >= 0 for r in rows))


def paired(a, b):
    return (bool(a.get("initial_fingerprint")) and a.get("initial_fingerprint") == b.get("initial_fingerprint")
            and a.get("dataset_contract") == b.get("dataset_contract")
            and len(a.get("steps", [])) == len(b.get("steps", []))
            and all(x.get("input_hash") and x["input_hash"] == y.get("input_hash")
                    for x,y in zip(a.get("steps", []), b.get("steps", []))))


def suspension_coverage(rows):
    previous = set(range(28))
    suspended = False
    reactivated = False
    for i,row in enumerate(rows):
        active = set(row.get("active_blocks", []))
        if not active or not active <= set(range(28)) or len(active) != len(row.get("active_blocks", [])):
            return False
        added = active - previous
        if sorted(added) != sorted(row.get("reactivated_blocks", [])):
            return False
        if added and any(row.get("blocks", {}).get(str(b),0) > 0 for b in added):
            reactivated = True
        suspended |= len(active) < 28
        probe = row.get("selective_probe", {}).get("speed_shadow")
        if probe:
            if active != set(range(28)) or probe.get("reference_active") != probe.get("candidate_active"):
                return False
            # The probe controls the following update, not its own full mask.
            if i+1 < len(rows) and set(rows[i+1].get("active_blocks", [])) != set(probe["reference_active"]):
                return False
        previous = active
    return suspended and reactivated


def require_fast_gate(output_dir):
    p = Path(output_dir).parent / REFERENCE / "optimizer-match-audit.json"
    if not p.is_file():
        raise RuntimeError("Vesper accelerated arm requires its completed compact/reference Astra control.")
    manifest = json.loads((p.parent.parent / "optimizer-match-manifest.json").read_text(encoding="utf-8"))
    count = manifest.get("expected_updates")
    contract = manifest.get("dataset_contract")
    short = bool((contract or {}).get("short", False))
    if (type(count) is not int or count < (SHORT_MIN_UPDATES if short else 24)
            or not isinstance(contract, dict)
            or type(contract.get("steps_per_epoch")) is not int or contract["steps_per_epoch"] < 1
            or contract.get("epochs") != resolved_epochs(contract["steps_per_epoch"], short)
            or count != contract["epochs"] * contract["steps_per_epoch"]):
        raise RuntimeError("Vesper accelerated arm requires a verified dataset contract.")
    a = json.loads(p.read_text(encoding="utf-8"))
    full_path = p.parent.parent / FULL / "optimizer-match-audit.json"
    if not full_path.is_file():
        raise RuntimeError("Vesper accelerated arm requires the matched unrestricted compact control.")
    full = json.loads(full_path.read_text(encoding="utf-8"))
    if not (_complete(a, REFERENCE, count, contract) and _complete(full, FULL, count, contract)
            and paired(full, a) and all(set(r.get("active_blocks", [])) == set(range(28)) for r in full["steps"])):
        raise RuntimeError("Vesper accelerated arm blocked: incomplete or unpaired compact controls.")
    shadow = shadow_gate(a["steps"], range(8,count+1,8) if short else (8,16,24))
    if not shadow["passed"] or not suspension_coverage(a["steps"]):
        raise RuntimeError("Vesper accelerated arm blocked: shadow mask or suspension/reactivation coverage failed.")
    if not shadow["has_fast_path"]:
        raise RuntimeError("Vesper accelerated arm blocked: all pairs used reference fallback; no acceleration exercised.")
    return a



def canonicalize_dataset(group, seed):
    """Stable research-only starting order, independent of cache enumeration.

    The actual epoch shuffle remains the dataset's original implementation.
    Reconstruct from this same canonical layout on each arm and resume.
    """
    layout = []
    for index, ds in enumerate(group.datasets):
        bm = ds.batch_manager
        if bm.live_pools or ds.current_epoch != 0:
            raise RuntimeError("Vesper requires a fresh fixed dataset pool")
        ds.seed = int(seed) + 1009*(index+1)
        def item_identity(item):
            return (str(item.item_key), str(item.latent_cache_path),
                    str(item.text_encoder_output_cache_path))
        bm.buckets = {r: sorted(bm.buckets[r], key=item_identity)
                      for r in sorted(bm.buckets, key=lambda k:tuple(map(str,k)))}
        bm.reindex()
        layout.append({"seed":ds.seed,"buckets":[{"resolution":list(r),
                      "items":[list(item_identity(item)) for item in items]}
                      for r,items in bm.buckets.items()]})
    return layout


def require_input_control(output_dir, case):
    """Every non-first arm must start from an already completed input control."""
    root = Path(output_dir).parent
    manifest = json.loads((root/"optimizer-match-manifest.json").read_text(encoding="utf-8"))
    cases = [r["__optimizer_match"] for r in manifest["settings"]]
    if case == cases[0]:
        return None
    if case not in cases:
        raise RuntimeError("Vesper case not in queue manifest")
    reference = REFERENCE if case == FAST else cases[0]
    path = root/reference/"optimizer-match-audit.json"
    if not path.is_file():
        raise RuntimeError("Vesper input control is missing")
    audit = json.loads(path.read_text(encoding="utf-8"))
    contract = manifest["dataset_contract"]
    trace = contract.get("trajectory_trace") is True
    if trace:
        if audit.get("status") != "diagnostic_complete" or any(not r.get("trajectory") for r in audit.get("steps",[])):
            raise RuntimeError("Vesper trajectory control is incomplete")
        validated = {**audit,"status":"measured"}
    else:
        validated = audit
    if not _complete(validated,reference,manifest["expected_updates"],contract):
        raise RuntimeError("Vesper input control is incomplete")
    if contract.get("input_schema") != 2 or any(not r.get("input_components") for r in audit["steps"]):
        raise RuntimeError("Vesper requires the new component-hash input control; requeue the short test")
    return audit


def check_input(control, index, initial, digest, components, active=None):
    if not 0 <= index < len(control["steps"]):
        raise RuntimeError("Vesper input control exhausted")
    row = control["steps"][index]
    if initial != control["initial_fingerprint"]:
        raise RuntimeError("Vesper initialization differs from input control")
    if digest != row["input_hash"] or components != row.get("input_components"):
        keys = sorted(set(components) | set(row.get("input_components",{})))
        different = [k for k in keys if components.get(k) != row["input_components"].get(k)]
        raise RuntimeError(f"Vesper input mismatch at update {index+1}; changed components: {different}; no optimizer update applied")
    # Different independent GPU trajectories may choose different masks.
    return None if active is None else sorted(set(active) ^ set(row["active_blocks"]))


def validate_fast_probe(snapshot, step):
    """Validate both formulations on the accelerated arm's own state."""
    if not isinstance(snapshot, dict) or snapshot.get("same_state_fast_gate") is not True:
        raise RuntimeError(f"Vesper missing same-state fast audit at update {step}; no optimizer update applied")
    report = snapshot.get("speed_shadow", {})
    if not shadow_gate([{"selective_probe": snapshot}], (step,))["passed"]:
        raise RuntimeError(f"Vesper same-state Astra mismatch at update {step}; no optimizer update applied")
    blocks = report["blocks"]
    if set(map(str,blocks)) != {str(i) for i in range(28)}:
        raise RuntimeError("Vesper invalid same-state block inventory")
    expected = {int(i): b["candidate"]["score"] for i,b in blocks.items()
                if b["candidate"]["score"] is not None}
    if {int(i):s for i,s in snapshot.get("cosines",{}).items()} != expected:
        raise RuntimeError("Vesper accelerated selector did not use audited candidate scores")
    for key in ("reference_ema","candidate_ema"):
        values = report.get(key)
        if values is None or len(values)!=28 or any(x is not None and not math.isfinite(x) for x in values):
            raise RuntimeError("Invalid same-state EMA telemetry")
        active = [i for i,x in enumerate(values) if x is None or x>0.]
        if not active:
            active = [max((x,i) for i,x in enumerate(values) if x is not None)[1]]
        if active != report[key.replace("_ema","_active")]:
            raise RuntimeError("Same-state mask inconsistent with audited EMA")
    return report


def expected_fast_active(rows, index):
    if index < 8 or (index+1) % 8 == 0:
        return list(range(28))
    previous = rows[index - index % 8 - 1].get("selective_probe", {})
    return sorted(validate_fast_probe(previous, index - index % 8)["candidate_active"])


def fast_gate_result(rows):
    summary = shadow_gate(rows,range(8,len(rows)+1,8))
    try:
        if not rows or not summary["passed"]:
            raise RuntimeError("Incomplete same-state audits")
        for i,row in enumerate(rows):
            if sorted(row["active_blocks"]) != expected_fast_active(rows,i):
                raise RuntimeError("Applied accelerated mask differs from own probe")
            if (i+1)%8 == 0:
                validate_fast_probe(row.get("selective_probe"),i+1)
        summary["passed"] = bool(summary["has_fast_path"] and suspension_coverage(rows))
    except (RuntimeError,KeyError,TypeError,ValueError,IndexError):
        summary["passed"] = False
    return summary


def require_finite_optimizer(optimizer, where):
    """Research-only safety boundary; do not serialize poisoned state."""
    from fizgig.training.numerical_safety import require_finite_tensors, tensor_leaves, NumericalError
    def scalars(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise NumericalError(f"Nonfinite Vesper optimizer scalar ({where})")
        if isinstance(value, dict):
            for child in value.values(): scalars(child)
        elif isinstance(value,(tuple,list)):
            for child in value: scalars(child)
    values = list(optimizer.state.values())
    scalars(values)
    require_finite_tensors(tensor_leaves(values), f"Vesper optimizer state ({where})")

