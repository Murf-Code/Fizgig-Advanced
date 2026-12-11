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

def calibration_case_values():
    """Canonical synthetic calibration recipe; keep the suite\'s explicit LR."""
    return dict(OPTIMIZER_TYPE="lora_tsd", OPTIMIZER_ARGS=COMPACT_ARGS,
                POLORA_MAGNITUDE="3")


def normalize_calibration_case(values):
    """Repair only the known tagged fresh synthetic queue case. Normal user
    jobs and resume requests retain strict recipe validation."""
    import re
    marker = str(values.get("__vram_calibration") or "")
    lora = str(values.get("LORA_NAME") or "")
    if (not re.fullmatch(r"[0-9a-f]{12}:[1-9][0-9]*", marker)
            or not lora.startswith("vcal-"+marker.split(":",1)[0]+"-")
            or not lora.endswith("-krea2-optimizer-lora_tsd")
            or values.get("RESUME_TRAINING")
            or str(values.get("OPTIMIZER_TYPE") or "").lower() != "lora_tsd"):
        return values
    from fizgig.training.optimizer_metadata import parse_optimizer_args
    try:
        args = parse_optimizer_args(str(values.get("OPTIMIZER_ARGS") or ""))
    except ValueError:
        return values
    if args == {"research_r13":"compact", "budget":"snr_inv"}:
        return {**values, **calibration_case_values()}
    return values


def is_candidate(optimizer, args):
    """Recognize the serialized compact recipe without importing torch."""
    if str(optimizer or "").strip().lower() != "lora_tsd":
        return False
    import ast
    tokens = [t.split("=", 1)[1] for t in str(args or "").split() if t.startswith("research_r13=")]
    if not tokens:
        return False
    try:
        value = ast.literal_eval(tokens[-1])
    except (ValueError, SyntaxError):
        value = tokens[-1]
    return value == "compact"


def recipe_problems(*, args, selective, compensation, finetune, accumulation, rate, ema,
                    adaptive, per_image, recaption, early_stop, staged, warmup=False,
                    scheduler="constant", warmup_steps=0, plain_lora=True):
    from fizgig.training.optimizers import parse_optimizer_args
    errors = []
    def need(condition, message):
        if not condition:
            errors.append("Vesper-ME: " + message)
    def equal(value, target):
        try:
            return float(value) == target
        except (TypeError, ValueError, OverflowError):
            return False
    try:
        selected = parse_optimizer_args(args or "")
        expected = parse_optimizer_args(COMPACT_ARGS)
        magnitude = selected.pop("magnitude_scale", None)
        expected.pop("magnitude_scale")
        canonical = selected == expected
        valid_magnitude = (not isinstance(magnitude, bool) and math.isfinite(float(magnitude))
                           and float(magnitude) > 0)
    except (ValueError, TypeError, OverflowError):
        canonical = False
        valid_magnitude = False
    need(canonical, "use the validated compact optimizer arguments (magnitude is adjustable).")
    need(valid_magnitude, "Magnitude must be positive and finite.")
    need(plain_lora and not finetune, "requires ordinary LoRA down/up factor pairs (not LoKR, slider, edit or fine-tune).")
    need(not compensation, "Selective LR compensation must be off.")
    try:
        count = float(accumulation)
        valid_accum = math.isfinite(count) and count >= 1 and count.is_integer()
    except (TypeError, ValueError, OverflowError):
        valid_accum = False
    need(valid_accum, "Gradient accumulation must be a positive whole number.")
    try:
        starting_rate = float(rate)
        valid_rate = math.isfinite(starting_rate) and starting_rate > 0
        if adaptive:
            valid_rate = valid_rate and 0 < starting_rate * 1e-6 < starting_rate < starting_rate * 1e6 and math.isfinite(starting_rate * 1e6)
    except (TypeError, ValueError, OverflowError):
        valid_rate = False
    need(valid_rate, "Learning rate must be positive and finite, within Adaptive LR bounds when enabled.")
    try:
        if str(ema).strip().lower().startswith("short"):
            valid_ema = True  # shared update-count-based EMA, including continuation
        else:
            decay = 0.0 if str(ema).strip().lower() == "off" else float(ema or 0.)
            valid_ema = math.isfinite(decay) and 0 <= decay < 1
    except (TypeError, ValueError, OverflowError):
        valid_ema = False
    need(valid_ema, "EMA must be Off, Short run, or a finite decay in [0, 1).")
    # Image weighting and epoch-boundary recaption use the shared trainer; they are not optimizer recipe constraints.
    # Validation early stop uses the shared trainer, with epoch-boundary continuation.
    need(not staged, "Staged training must be off.")
    need(adaptive or (str(scheduler or "constant").lower() == "constant" and equal(warmup_steps or 0, 0)),
         "Use a constant LR schedule with zero warm-up steps.")
    return errors


def training_method(*, global_replay, selective):
    return "selective_global_replay" if selective else "global_replay" if global_replay else "standard"


def resume_magnitude(payload, current):
    """Older compact checkpoints had a fixed magnitude of three."""
    saved = float(payload.get("magnitude_scale", 3.0))
    if not math.isfinite(saved) or saved <= 0:
        raise RuntimeError("Invalid saved Vesper magnitude")
    if saved != float(current):
        raise RuntimeError("Vesper continuation requires the original magnitude")
    return saved


def continuation_counter(payload, *, method, step, scales):
    """Existing version-1 Selective sidecars remain readable. No cross-method resume."""
    saved_method = payload.get("training_method", "selective_global_replay" if payload.get("selector") is not None else "standard")
    if saved_method != method or (payload.get("selector") is not None) != (method == "selective_global_replay"):
        raise RuntimeError("Vesper checkpoint training method differs; start from exported LoRA weights instead")
    counter = payload.get("counter")
    if type(counter) is not int or not 0 <= counter <= step:
        raise RuntimeError("Vesper checkpoint step counters disagree")
    # Skipped/excluded images advance the data step, not optimizer/selector updates.
    if method == "selective_global_replay":
        selector = payload["selector"]
        if not isinstance(selector, dict) or selector.get("meta", {}).get("optimizer_steps") != counter:
            raise RuntimeError("Vesper checkpoint selector/optimizer update counters disagree")
    if "scales" in payload and list(scales) != payload["scales"]:
        raise RuntimeError("Vesper checkpoint adapter scales differ")
    return counter


def require_resume_recipe(meta, *, order, rate, batch, accumulation, adaptive=False, adaptive_on_val=True):
    if (meta.get("epoch_order") != order or meta.get("learning_rate") != rate
            or meta.get("batch_size", 1) != batch
            or meta.get("gradient_accumulation_steps") != accumulation):
        raise RuntimeError("Vesper WIP resume requires unchanged training order, rate and batching")
    saved = meta.get("adaptive_lr_state")
    if (saved is not None) != bool(adaptive):
        raise RuntimeError("Vesper resume requires the original Adaptive LR mode")
    if adaptive and (not isinstance(saved, dict) or not saved
                     or meta.get("vesper_adaptive_lr_on_val") is not bool(adaptive_on_val)):
        raise RuntimeError("Vesper resume requires saved Adaptive LR state and the original loss signal")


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

def shadow_gate(rows, expected_probes=(8,16,24), *, allow_unscored=False):
    """Only real, complete, same-input probes qualify the accelerated path."""
    probes = [r["selective_probe"]["speed_shadow"] for r in rows
              if r.get("selective_probe", {}).get("speed_shadow")]
    parity = (bool(expected_probes) and [p["step"] for p in probes] == list(expected_probes)
              and all(p["pairs"] == 224 and len(p["blocks"]) == 28
                      and (p["valid_reference_blocks"] > 0 or (allow_unscored and p["valid_reference_blocks"] == 0))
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


def validate_fast_probe(snapshot, step, *, prior=None, allow_unscored=False):
    """Verify same-state evidence, recompute EMA and require exact decision parity.

    The persisted prior is checked against live driver state before the step
    and against the preceding audited probe when reading history.
    """
    def reject(detail):
        raise RuntimeError(f"Vesper same-state Astra mismatch at update {step}: {detail}; no optimizer update applied")
    def score(x):
        return x is None or (type(x) in (int,float) and math.isfinite(x) and -1. <= x <= 1.)
    if not isinstance(snapshot, dict) or snapshot.get("same_state_fast_gate") is not True:
        reject("missing same-state fast audit")
    report = snapshot.get("speed_shadow", {})
    try:
        if not shadow_gate([{"selective_probe": snapshot}], (step,), allow_unscored=allow_unscored)["passed"]:
            reject("pair/block/mask parity")
        if any(type(report[k]) is not int for k in ("step","pairs","fallbacks","invalid_pairs","pair_mismatches","valid_reference_blocks","valid_candidate_blocks")):
            reject("invalid audit counts")
        if any(type(report[k]) not in (int,float) or not math.isfinite(report[k]) or report[k]<0
               for k in ("reference_pair_seconds","candidate_pair_seconds","max_term_relative_error")):
            reject("invalid timing or error telemetry")
        blocks = report["blocks"]
        if len(blocks)!=28 or set(map(str,blocks)) != {str(i) for i in range(28)}:
            reject("invalid block inventory")
        old = snapshot["same_state_prior_ema"]
        if not isinstance(old,list) or len(old)!=28 or not all(score(x) for x in old):
            reject("invalid shared prior EMA")
        if prior is not None and old != list(prior):
            reject("shared prior differs from actual history")
        if step==8 and old != [None]*28:
            reject("first probe must start with empty EMA history")
        decay = snapshot["same_state_decay"]
        if type(decay) not in (int,float) or decay != .5:
            reject("unexpected score decay")
        scores = {"reference":{},"candidate":{}}
        for i,b in blocks.items():
            if b.get("matched") is not True or b.get("missing") is not False:
                reject("invalid block evidence")
            a,z=b["reference"],b["candidate"]
            x,y=a["score"],z["score"]
            if not score(x) or not score(y) or (x is None)!=(y is None):
                reject("invalid block scores")
            if x is not None and (abs(x-y)>1e-9 or (x>0)!=(y>0)):
                reject("block score mismatch")
            if a["reason"] != z["reason"]:
                reject("block reason mismatch")
            u,w=a["observability"],z["observability"]
            if any(k is not None and (type(k) not in (int,float) or not math.isfinite(k) or k<0) for k in (u,w)):
                reject("invalid observability")
            if (u is None)!=(w is None) or (u is not None and abs(u-w)>1e-8):
                reject("observability mismatch")
            for key,value in (("reference",x),("candidate",y)):
                if value is not None: scores[key][int(i)]=value
        if (not scores["reference"] and not allow_unscored) or any(report["valid_"+k+"_blocks"]!=len(s) for k,s in scores.items()):
            reject("invalid scored block count")
        cosines=snapshot["cosines"]
        if len(cosines)!=len(scores["candidate"]) or {int(i):s for i,s in cosines.items()} != scores["candidate"]:
            reject("applied scores differ from audited candidate")
        masks=[]
        for key,s in scores.items():
            # Independent recomputation of the runtime EMA rule.
            values=[None if i not in s else s[i] if x is None else decay*x+(1.-decay)*s[i]
                    for i,x in enumerate(old)]
            active=[i for i,x in enumerate(values) if x is None or x>0.]
            if not active:
                active=[max((x,i) for i,x in enumerate(values) if x is not None)[1]]
            recorded=report[key+"_ema"]
            if not isinstance(recorded,list) or len(recorded)!=28 or not all(score(x) for x in recorded) or recorded!=values:
                reject("EMA does not follow audited scores and shared prior")
            if report[key+"_active"]!=active:
                reject("mask does not follow recomputed EMA")
            masks.append(active)
        if masks[0]!=masks[1]:
            reject("near-boundary EMA decision mismatch")
    except (KeyError,TypeError,ValueError,IndexError,AttributeError) as exc:
        reject(f"malformed audit ({type(exc).__name__})")
    return report


def expected_fast_active(rows, index):
    if index < 8 or (index+1) % 8 == 0:
        return list(range(28))
    previous = rows[index - index % 8 - 1].get("selective_probe", {})
    return sorted(validate_fast_probe(previous, index - index % 8)["candidate_active"])


def fast_gate_result(rows):
    summary = {"passed":False,"has_fast_path":False}
    try:
        summary = shadow_gate(rows,range(8,len(rows)+1,8))
        if not rows or not summary["passed"]:
            raise RuntimeError("Incomplete same-state audits")
        validate_fast_history(rows)
        summary["passed"] = bool(summary["has_fast_path"] and suspension_coverage(rows))
    except (RuntimeError,KeyError,TypeError,ValueError,IndexError,AttributeError):
        summary["passed"] = False
    return summary


def validate_fast_history(rows):
    """Verify every completed update, including a partial epoch audit on resume."""
    prior=[None]*28
    active=list(range(28))
    previous=active
    for i,row in enumerate(rows,1):
        if (type(row.get("update")) is not int or row["update"]!=i or row.get("inactive_state_unchanged") is not True
                or sorted(row["active_blocks"])!=active
                or any(type(b) is not int for b in row["active_blocks"])
                or sorted(row.get("reactivated_blocks",[]))!=sorted(set(active)-set(previous))):
            raise RuntimeError("Vesper invalid accelerated update or applied mask history")
        movement=row.get("blocks",{})
        norm=row.get("norm")
        if (type(norm) not in (int,float) or not math.isfinite(norm) or norm<0
                or set(movement)!={str(b) for b in range(28)}
                or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in movement.values())
                or any(movement[str(b)]!=0 for b in set(range(28))-set(active))):
            raise RuntimeError("Vesper invalid accelerated movement history")
        if not math.isclose(norm,math.hypot(*movement.values()),rel_tol=1e-8,abs_tol=1e-15):
            raise RuntimeError("Vesper aggregate movement differs from block movement")
        previous=active
        if i%8==0:
            result=validate_fast_probe(row.get("selective_probe"),i,prior=prior)
            prior=list(result["candidate_ema"])
            active=list(result["candidate_active"])
        elif row.get("selective_probe") is not None:
            raise RuntimeError("Vesper unexpected probe outside scheduled update")
        elif (i+1)%8==0:
            active=list(range(28))
    return prior,active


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
    groups = [{k:v for k,v in g.items() if k!="params"} for g in getattr(optimizer,"param_groups",[])]
    scalars(values)
    scalars(groups)
    require_finite_tensors(tensor_leaves(values), f"Vesper optimizer state ({where})")
    require_finite_tensors(((str(i),p) for i,p in enumerate(p for g in getattr(optimizer,"param_groups",[]) for p in g["params"])),
                           f"Vesper optimizer factors ({where})")

