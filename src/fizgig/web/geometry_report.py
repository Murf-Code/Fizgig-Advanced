"""Persistent comparison status and consolidated logs. No GPU or web imports."""
import json
import logging
import re
import shutil
import threading
import time
import zipfile
from fizgig.web.geometry_benchmark import is_feasibility, SOAP_NAMES, ADAM_CASES
from fizgig.web import memory_benchmark
from pathlib import Path

LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
REPORT = "matrix-geometry-report.json"
COMBINED = "matrix-geometry-comparison.log"
BUNDLE = "matrix-geometry-results.zip"
TERMINAL = {"finished", "failed", "stopped", "removed"}
NUM = r"([0-9.eE+-]+)"


def _atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(root, report):
    statuses = [r["status"] for r in report["runs"]]
    report["status"] = ("complete" if all(s == "finished" for s in statuses)
                        else ("partial" if any(s == "finished" for s in statuses) else "failed")
                        if all(s in TERMINAL for s in statuses)
                        else "partial" if any(s in ("blocked", "stopped", "paused", "failed", "removed") for s in statuses)
                        else "in_progress")
    report["updated_at"] = time.time()
    _atomic(root / REPORT, json.dumps(report, indent=2, allow_nan=False))
    lines = ["Fizgig Matrix Geometry optimizer pilot", "Status: " + report["status"],
             "Dataset: " + report["dataset"], "", "Case | Rank | MP | Status | updates | fixed trials | step ms | CUDA allocated GiB | CUDA reserved GiB | GPU peak GiB | RAM peak GiB | process shared GPU GiB | post-training validation"]
    for r in report["runs"]:
        perf = r.get("performance", {})
        val = r.get("validation", [])
        fit = dict(r.get("feasibility") or {})
        quality = r.get("quality_epochs", []) or r.get("adam_epoch", [])
        if quality:
            peaks = [e.get("cuda_peaks_bytes") for e in quality if len(e.get("cuda_peaks_bytes", [])) == 2]
            if peaks:
                fit.update(cuda_peak_allocated_bytes=max(p[0] for p in peaks),
                           cuda_peak_reserved_bytes=max(p[1] for p in peaks), updates=quality[-1].get("updates"))
        config = r.get("settings", {})
        gib = lambda key: round(fit[key] / 2**30, 3) if key in fit else "-"
        lines.append(" | ".join(map(str, [r["case"], config.get("NETWORK_DIM", "-"),
                     config.get("DATASET_MEGAPIXELS", "-"), r["status"], fit.get("updates", "-") if r["case"] in memory_benchmark.FIXED_NAMES else fit.get("updates", perf.get("steps", "-")), fit.get("trials", len(r.get("fixed_trials", [])) if r["case"] in memory_benchmark.FIXED_NAMES else "-"),
                     "-" if r["case"] in memory_benchmark.FIXED_NAMES else perf.get("step_ms", "-"), gib("cuda_peak_allocated_bytes"), gib("cuda_peak_reserved_bytes"),
                     perf.get("vram_peak_gb", "-"), perf.get("system_ram_peak_gib", "-"),
                     perf.get("process_shared_gpu_peak_gib", "-"),
                     val[-1]["loss"] if len(val) > 1 else "-"])))
    for r in report["runs"]:
        lines.extend(["", "=" * 78, r["case"] + " | " + r["status"], "=" * 78])
        if r.get("reason"):
            lines.append(r["reason"])
        if r.get("memory_phase_peaks_bytes"):
            lines.append("Memory phase peaks (allocated/reserved bytes): " + json.dumps(r["memory_phase_peaks_bytes"], sort_keys=True))
        if r.get("memory_states"):
            lines.append("Last memory inventory: " + json.dumps(r["memory_states"][-1], sort_keys=True))
        if r.get("training_seconds_per_update") is not None:
            lines.append(f"Instrumented training seconds/update: {r['training_seconds_per_update']:.4f}" + (f"; whole job seconds/update: {r['whole_job_seconds_per_update']:.4f}" if r.get("whole_job_seconds_per_update") is not None else ""))
        if r.get("adam_pair"):
            lines.append("Adam comparison: "+r["adam_pair"])
        if r["case"] in ADAM_CASES and r.get("optimizer_ms_mean_after_warmup") is not None:
            lines.append(f"Synchronized optimizer ms (after warmup): {r['optimizer_ms_mean_after_warmup']:.4f}; epoch timing includes instrumentation")
        for f in r.get("logs", []):
            try:
                lines.append((root / f).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                lines.append("Log unavailable: " + f)
    _atomic(root / COMBINED, "\n".join(lines) + "\n")
    if all(s in TERMINAL for s in statuses):
        tmp = root / (BUNDLE + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
            for name in (REPORT, COMBINED,"adam-input-contract.json"):
                if (root/name).is_file():
                    bundle.write(root / name, name)
            for run in report["runs"]:
                for name in run.get("samples", []) + run.get("logs", []):
                    path = root / name
                    if path.is_file():
                        bundle.write(path, name)
        tmp.replace(root / BUNDLE)


def create(root, dataset, configs, *, adam_contract=None):
    root = Path(root)
    with _LOCK:
        root.mkdir(parents=True, exist_ok=False)
        if adam_contract is not None:
            _atomic(root / "adam-input-contract.json",json.dumps(adam_contract,indent=2,allow_nan=False))
        runs = [{"case": v["__geometry_compare"], "name": v["LORA_NAME"], "lr": v["LEARNING_RATE"],
                 "output": v["__geometry_compare"], "status": "queued", "logs": [],
                 "settings": {k: x for k, x in v.items() if not k.startswith("__") or k in ("__geometry_park_vae", "__geometry_full_validation")}} for v in configs]
        _save(root, {"version": 1, "dataset": str(dataset), "created_at": time.time(), "scope": ("Adam family validation: matched FP32 native/ME Lion and AdEMAMix at ranks 32/64, fixed 1 MP, 26 swaps; one seed" if any(r["case"] in ADAM_CASES for r in runs) else "ME closeout v2: unchunked vs bounded PoLoRA, recovered Round 13 reference vs compact TSD, rank16 historical TSD learning baseline; sampled optimizer peaks; common combined trainer" if any(r["case"] in memory_benchmark.CLOSEOUT_CASES for r in runs) else "Full validation: CUDA/VAE diagnostics and 26-swap 1 MP FP32 Muon-ME, PoLoRA reference/ME, bounded ChunkedSOAP and approximate CompactSOAP" if any(r["case"] == "cuda-boundary-check" for r in runs) else "Rounds 9B/9C/10/11: short FP32 paired and CPU common-gradient probes; two fresh five-epoch normal training comparisons" if any(r["case"] in memory_benchmark.LEGACY_FULL_QUALITY_NAMES for r in runs) else "High-resolution FP32 epoch safety v3 (explicit VAE residency): two-epoch EMA preflights and matched five-epoch rank16/32 control and combined arms" if any(r["case"] in memory_benchmark.HIGHRES_CASES for r in runs) else "Round 9B quality-first FP32 early-gradient-clear and backward operations; matched 21 swaps; instrumented timing" if any(r["case"] in memory_benchmark.R9B_NAMES for r in runs) else "Round 9A paired real optimizer updates; three backward operations and BF16 momentum; instrumented timing" if any(r["case"] in memory_benchmark.R9_NAMES for r in runs) else "Round 8B combined fixed-state 16/15 swap feasibility; zero updates" if any(r["case"] == "suite-swap15" for r in runs) else "Round 8 isolated backward optimization screening; conditional combined and lower-swap arms; zero updates" if any(r["case"] in memory_benchmark.SUITE_NAMES for r in runs) else "backward active requested-byte peak attribution; zero optimizer updates; traced final trial" if any(r["case"] in memory_benchmark.PROFILE_NAMES for r in runs) else "fixed-state backward diagnostic; zero optimizer updates; synchronized allocator boundaries" if any(r["case"] in memory_benchmark.FIXED_NAMES for r in runs) else "paired numerical diagnostic; sampled gradients and displacements; timings include instrumentation" if any(r["case"] in memory_benchmark.PAIR_NAMES for r in runs) else "one-seed feasibility pilot; provisional optimizer rates"), "runs": runs})


def parse_log(text):
    epochs, validation, feasibility = [], [], None
    buckets = []
    optimizer_timing, tsd_stats, tangent_stats = [], [], []
    failure = None
    for line in text.splitlines():
        opt = re.search(r"\[geometry-opt\] update=(\d+) ms=" + NUM + r" allocated_bytes=(\d+) reserved_bytes=(\d+) alloc_retries=(\d+)", line)
        if opt:
            optimizer_timing.append({"update": int(opt[1]), "ms": float(opt[2]), "allocated_bytes": int(opt[3]), "reserved_bytes": int(opt[4]), "alloc_retries_cumulative": int(opt[5])})
        tsd = re.search(r"\[geometry-tsd\] update=(\d+) max_change=" + NUM + r" warm=(\d+) unchanged=(\d+) shrunk=(\d+) pairs=(\d+)", line)
        if tsd:
            tsd_stats.append({"update": int(tsd[1]), "max_change": float(tsd[2]), "warm": int(tsd[3]), "unchanged": int(tsd[4]), "shrunk": int(tsd[5]), "pairs": int(tsd[6])})
        tangent = re.search(r"\[geometry-tangent\] update=(\d+) pairs=(\d+) budget_min=" + NUM + r" budget_mean=" + NUM + r" budget_max=" + NUM + r" lr_factor_mean=" + NUM + r" change_sum=" + NUM, line)
        if tangent:
            tangent_stats.append({"update": int(tangent[1]), "pairs": int(tangent[2]), "budget_min": float(tangent[3]),
                                  "budget_mean": float(tangent[4]), "budget_max": float(tangent[5]),
                                  "lr_factor_mean": float(tangent[6]), "change_sum_all_pairs": float(tangent[7])})
        bucket = re.search(r"bucket: \((\d+), (\d+)\), count: (\d+)", line)
        if bucket:
            buckets.append({"width": int(bucket[1]), "height": int(bucket[2]), "count": int(bucket[3])})
        if re.search(r"CUDA out of memory|torch\.(?:cuda\.)?OutOfMemoryError|CUDA error: out of memory", line, re.I):
            failure = "cuda_oom"
        if re.search(r"\bScratchBudgetError:", line):
            failure = "scratch_budget"
        m = re.search(r"epoch (\d+)/(\d+)\s+avr_loss=" + NUM + r"\s+step=(\d+)\s+" + NUM + r"s/step", line)
        if m:
            epochs.append({"epoch": int(m[1]), "step": int(m[4]), "loss": float(m[3]), "seconds_per_step": float(m[5])})
        m = re.search(r"\[validation\] step (\d+) \(([^)]+)\): loss " + NUM, line)
        if m:
            validation.append({"step": int(m[1]), "phase": m[2], "loss": float(m[3])})
        m = re.search(r"\[geometry-fit\] complete updates=(\d+) allocated_bytes=(\d+) reserved_bytes=(\d+) wall_seconds=" + NUM, line)
        if m:
            feasibility = {"updates": int(m[1]), "cuda_peak_allocated_bytes": int(m[2]),
                           "cuda_peak_reserved_bytes": int(m[3]), "training_wall_seconds": float(m[4])}
        m = re.search(r"\[geometry-fixed-fit\] complete trials=(\d+) updates=0 allocated_bytes=(\d+) reserved_bytes=(\d+) wall_seconds=" + NUM, line)
        if m:
            feasibility = {"trials": int(m[1]), "updates": 0, "cuda_peak_allocated_bytes": int(m[2]),
                           "cuda_peak_reserved_bytes": int(m[3]), "diagnostic_wall_seconds": float(m[4])}
    soap = {}
    for key in ("input", "identity", "epoch"):
        marker = "[soap-final-" + key + "] "
        records = []
        for line in text.splitlines():
            if marker in line:
                try:
                    records.append(json.loads(line.split(marker,1)[1]))
                except ValueError:
                    pass
        soap["soap_" + key] = records
    adam = {}
    for key in ("input","identity","epoch","validation"):
        marker = "[adam-final-" + key + "] "
        records=[]
        for line in text.splitlines():
            if marker in line:
                try:
                    records.append(json.loads(line.split(marker,1)[1]))
                except ValueError:
                    pass
        adam["adam_"+key]=records
    parsed = memory_benchmark.parse_memory_log(text)
    identities = [line.split("[geometry-quality-optimizer] ", 1)[1] for line in text.splitlines()
                  if "[geometry-quality-optimizer] " in line]
    if len(identities) == 1 and parsed.get("memory_config"):
        try:
            parsed["memory_config"][-1].update(json.loads(identities[0]))
        except (ValueError, TypeError):
            pass
    return {**parsed, **soap, **adam, "epochs": epochs, "validation": validation, "feasibility": feasibility,
            "reported_buckets": buckets, "failure_kind": failure,
            "optimizer_timing": optimizer_timing, "tsd_stats": tsd_stats, "tangent_stats": tangent_stats,
            "optimizer_ms_mean_after_warmup": (sum(x["ms"] for x in optimizer_timing if x["update"] > 3) /
                sum(x["update"] > 3 for x in optimizer_timing)) if any(x["update"] > 3 for x in optimizer_timing) else None}


def update(output, case, status, *, log_path=None, reason="", wall_seconds=None):
    """Best effort for older queues without a manifest; never break training to write a report."""
    if not case or not output:
        return
    output = Path(output)
    root = output.parent
    if not (root / REPORT).is_file():
        return
    try:
        with _LOCK:
            report = _read_json(root / REPORT)
            run = next(r for r in report["runs"] if r["case"] == case)
            run.update(status=status, reason=reason)
            if status == "running":
                run["started_at"] = time.time()
            if wall_seconds is not None:
                run["wall_seconds"] = round(wall_seconds, 2)
            if status in TERMINAL or status == "paused":
                run["ended_at"] = time.time()
            if log_path and Path(log_path).is_file():
                output.mkdir(parents=True, exist_ok=True)
                dest = output / ("comparison-run-%02d.log" % (len(run["logs"]) + 1))
                shutil.copyfile(log_path, dest)
                run["logs"].append(dest.relative_to(root).as_posix())
                raw = "\n".join((root / f).read_text(encoding="utf-8", errors="replace") for f in run["logs"])
                run.update(parse_log(raw))
            from fizgig.web.full_validation import CASES as diagnostics, verify as verify_diagnostic
            if case in diagnostics:
                evidence = [line.split("[geometry-full-validation] ",1)[1] for line in locals().get("raw","").splitlines()
                            if "[geometry-full-validation] " in line]
                try:
                    run["full_validation"] = json.loads(evidence[-1]) if len(evidence)==1 else None
                except ValueError:
                    run["full_validation"] = None
                if status == "finished":
                    problem = verify_diagnostic(case, run["full_validation"])
                    if problem:
                        run.update(status="failed", reason=problem)
                elif status == "failed":
                    run["reason"] = "Correctness diagnostic failed; see traceback and partial evidence."
            if is_feasibility(case) and status == "finished" and not run.get("feasibility"):
                run.update(status="failed", reason="Missing feasibility completion telemetry; do not infer GPU fit.")
            if case in memory_benchmark.CASE_MAP and run["status"] == "finished":
                problem = memory_benchmark.verify_memory_run(case, run)
                if problem:
                    run.update(status="failed", reason=problem)
            if status == "failed" and run.get("failure_kind") == "cuda_oom":
                run["reason"] = "CUDA out of memory (fixed settings; no automatic reduction)."
            if status == "failed" and "ROUND9Q GATE:" in locals().get("raw",""):
                run["reason"] = next((line.strip() for line in raw.splitlines() if "RuntimeError: ROUND9Q GATE:" in line), "Full quality prerequisite blocked; see log.")
                run["gate_kind"] = ("capacity" if "600 MiB" in run["reason"] else "correctness" if "Correctness prerequisite" in run["reason"] or "cuda-boundary-check:" in run["reason"] or "vae-residency-check:" in run["reason"] else "other_prerequisite")
            if (status == "failed" and case in memory_benchmark.HIGHRES_CASES
                    and not run.get("failure_kind") and "ROUND9Q GATE:" not in locals().get("raw","")):
                # Preserve the actual terminal exception for the next arm's gate.
                errors = [line.strip() for line in locals().get("raw","").splitlines()
                          if re.match(r"^[\w.]+(?:Error|Exception):", line.strip())]
                if errors:
                    run["reason"] = errors[-1]
            if status == "failed" and run.get("failure_kind") == "scratch_budget":
                run["reason"] = "Optimizer scratch-budget preflight refused the configuration; not an allocation failure."
            perf = output / (".perf_" + run["name"] + ".json")
            if perf.is_file():
                try:
                    run["performance"] = _read_json(perf).get("summary", {})
                except (OSError, ValueError):
                    pass
            run["samples"] = sorted(f.relative_to(root).as_posix() for f in (output / "sample").rglob("*")
                                    if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
            if case in memory_benchmark.ALL_FULL_QUALITY_NAMES and run["status"] == "finished":
                try:
                    records = _read_json(output / "sample" / (".prompts_" + run["name"] + ".json"))
                    run["sample_prompts_by_epoch"] = {k:v for k,v in records.items() if k.isdigit()}
                except (OSError, ValueError, AttributeError):
                    run["sample_prompts_by_epoch"] = {}
                reference = next((r for r in report["runs"] if r["case"] == memory_benchmark.quality_control(case)), None)
                problem = memory_benchmark.verify_full_quality(case, run, reference)
                if not problem:
                    updates = run["quality_epochs"][-1]["updates"]
                    run["training_seconds_per_update"] = sum(e["training_seconds"] for e in run["quality_epochs"])/updates
                    run["whole_job_seconds_per_update"] = run["wall_seconds"]/updates
                if problem:
                    run.update(status="failed", reason=problem)
            if case in memory_benchmark.CLOSEOUT_CASES and run["status"] == "finished":
                peer = next((r for r in report["runs"] if r["case"] == memory_benchmark.closeout_partner(case)), None)
                if peer is not None:
                    if peer.get("status") != "finished":
                        run["closeout_pair"] = "reference not completed; feasibility only"
                    else:
                        fixed = ("NETWORK_DIM","NETWORK_ALPHA","BLOCKS_SWAP","SEED","LEARNING_RATE",
                                 "DATASET_MEGAPIXELS","MAX_GRAD_NORM","SAMPLE_PROMPT","SAMPLE_SEED","FAMILY_EMA")
                        match = (run["quality_inputs"] == peer["quality_inputs"] and
                                 all(run["settings"].get(k) == peer["settings"].get(k) for k in fixed))
                        run["closeout_pair"] = "matched manifest and settings" if match else "MISMATCH: do not compare"
            if case == "hires-closeout-tsd-r13-compact-r16-combined26" and run["status"] == "finished":
                baseline = next((r for r in report["runs"] if r["case"] == "hires-closeout-tsd-legacy-r16-combined26"), {})
                fixed = ("NETWORK_DIM","NETWORK_ALPHA","BLOCKS_SWAP","SEED","LEARNING_RATE","DATASET_MEGAPIXELS",
                         "SAMPLE_PROMPT","SAMPLE_SEED","FAMILY_EMA","BATCH_SIZE","GRADIENT_ACCUMULATION")
                match = (baseline.get("status") == "finished" and baseline.get("quality_inputs") == run.get("quality_inputs")
                         and all(run["settings"].get(k) == baseline["settings"].get(k) for k in fixed))
                run["closeout_learning_baseline"] = ("matched inputs; different optimizer mathematics and clipping, learning recipe comparison only"
                                                    if match else "baseline missing or mismatch; do not infer learning advantage")
            if case in ADAM_CASES and run["status"]=="finished":
                from fizgig.web.adam_contract import evidence_problem, digest
                problem=evidence_problem(run,root,ADAM_CASES[case][1])
                contract_path=root/"adam-input-contract.json"
                if not problem and (not contract_path.is_file() or run["adam_input"][0]["frozen_contract"]!=digest(_read_json(contract_path))):
                    problem="Missing or mismatched frozen Adam contract"
                if problem:
                    run.update(status="failed",reason=problem)
            if case in ADAM_CASES and run["status"]=="finished":
                inputs,identity,epochs=run.get("adam_input",[]),run.get("adam_identity",[]),run.get("adam_epoch",[])
                updates=inputs[0].get("steps_per_epoch",0)*3 if len(inputs)==1 else 0
                expected=ADAM_CASES[case][1]
                timings=run.get("optimizer_timing",[])
                if (len(identity)!=1 or identity[0].get("case")!=case
                        or identity[0].get("recipe",{}).get("id")!=expected or not updates
                        or [e.get("epoch") for e in epochs]!=[1,2,3]
                        or [e.get("updates") for e in epochs]!=[updates//3,2*updates//3,updates]
                        or [t.get("update") for t in timings]!=list(range(1,updates+1))
                        or len(run.get("validation",[]))<4 or not run.get("samples")
                        or any(len(e.get("cuda_peaks_bytes",[]))!=2 for e in epochs)):
                    run.update(status="failed",reason="Missing Adam identity, epoch, validation, sample or timing evidence")
                else:
                    run["training_seconds_per_update"]=sum(e["training_seconds"] for e in epochs)/updates
                    if run.get("wall_seconds"):
                        run["whole_job_seconds_per_update"]=run["wall_seconds"]/updates
                    peer_case=case.replace("-native-","-me-") if "-native-" in case else case.replace("-me-","-native-")
                    peer=next((r for r in report["runs"] if r["case"]==peer_case),None)
                    if peer and peer.get("status")=="finished":
                        matched=(peer.get("adam_input")==inputs and
                                 peer["adam_identity"][0]["initial_fingerprint"]==identity[0]["initial_fingerprint"] and
                                 peer["adam_validation"]==run["adam_validation"] and
                                 [e["realized_input_digest"] for e in peer["adam_epoch"]]==[e["realized_input_digest"] for e in epochs])
                        run["adam_pair"]="matched frozen inputs, realized order and initialization" if matched else "MISMATCH: do not compare"
                        peer["adam_pair"]=run["adam_pair"]
                        if not matched:
                            for arm in (run,peer):
                                arm.update(status="failed",reason="Adam comparison identity mismatch; execution completed but evidence is not comparable")
            if case in SOAP_NAMES and run["status"] == "finished":
                inputs, identity, epochs = run.get("soap_input",[]),run.get("soap_identity",[]),run.get("soap_epoch",[])
                updates = inputs[0].get("steps_per_epoch",0)*5 if len(inputs)==1 else 0
                if (len(identity)!=1 or identity[0].get("case")!=case or not updates
                        or [e.get("epoch") for e in epochs]!=list(range(1,6))
                        or [e.get("updates") for e in epochs]!=[updates*i//5 for i in range(1,6)]
                        or epochs[-1].get("minimum_moment_age",0)<20
                        or len(run.get("validation",[]))<6 or len(run.get("samples",[]))<24
                        or len(run.get("optimizer_timing",[]))!=updates):
                    run.update(status="failed", reason="Missing SOAP comparison identity, refresh, epoch, validation, sample or timing evidence")
                else:
                    run["training_seconds_per_update"] = sum(e["training_seconds"] for e in epochs)/updates
                    run["whole_job_seconds_per_update"] = run["wall_seconds"]/updates
                    peer = next((r for r in report["runs"] if r["case"] in SOAP_NAMES and r["case"]!=case),None)
                    if peer and peer.get("status")=="finished":
                        match = (peer.get("soap_input")==inputs and
                                 peer.get("soap_identity",[{}])[0].get("initial_fingerprint")==identity[0].get("initial_fingerprint"))
                        run["soap_pair"] = "matched dataset manifest and initialization" if match else "MISMATCH: do not compare"
                        peer["soap_pair"] = run["soap_pair"]
            val = run.get("validation", [])
            if len(val) > 1 and run.get("wall_seconds", 0) > 0:
                run["validation_loss_reduction_per_wall_minute"] = (val[0]["loss"] - val[-1]["loss"]) * 60 / run["wall_seconds"]
            _save(root, report)
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        LOG.exception("Could not update matrix geometry comparison report for %s", case)
