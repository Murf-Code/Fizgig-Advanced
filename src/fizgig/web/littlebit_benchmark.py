"""Fixed Krea2 frozen-base comparison; in-tree independent codec."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tomllib
import zipfile

# Legacy codecs remain available via native_codec; this is the focused short queue.
CASES = {"stock": ("int8", 0), "nf4": ("nf4", 0),
         "q6": ("q6", 0), "q6-had": ("q6-had", 0),
         "q4-had": ("q4-had", 0), "hqq-had": ("hqq-had", 0),
         "lb2-r512-hqq": ("lb2-hqq", 512), "mixed": ("mixed", 0)}
CASES["stock-repeat"] = ("int8",0)
COMBINED_CASE="compression-me"
COMBINED_IMPLEMENTATION="compression-speed-v2"
from fizgig.web.fixed_refit_plan import CASE as ACCURACY_CASE, IMPLEMENTATION as ACCURACY_IMPLEMENTATION
SMOKE_CASES=("stock","stock-repeat","q6-had")
LEGACY_CASES=tuple(CASES)
CASES.update({k:(k,0) for k in ("qh2","qh3","qh-mix25")})
QH_CASES=("stock","q4-had","qh3","qh-mix25","qh2","q6-had")
QH_MPS=("0.25","0.50","0.75","1.00")
QH_IMPLEMENTATION="qh-v2-headroom"
PRECISION_IMPLEMENTATION="lb-precision-retest-v2"
PRECISION_CASES=tuple(k+suffix for k in ("stock","q4-had","lb1-r512","lb2-r512") for suffix in ("","-fp32"))
CASES.update({k:("precision-retest",0) for k in PRECISION_CASES if k not in CASES})
IMPLEMENTATION = "independent-v5-gpu-smoke"
EPOCHS = 1
SWAPS = 22  # fixed deployment evaluation only; all training starts resident
RAW_SWAPS = 26
COMMON = {
    "FAMILY_KIND": "standard", "NETWORK_TYPE": "LoRA (standard)",
    "KREA2_TRAINING_METHOD": "Standard", "KREA2_SELECTIVE_BLOCK_CHECK": False,
    "KREA2_DIRECTION_EDIT": False,
    "NETWORK_DIM": "32", "NETWORK_ALPHA": "32", "LEARNING_RATE": "0.00025",
    "OPTIMIZER_TYPE": "muon", "GRADIENT_ACCUMULATION": "1", "BATCH_SIZE": "1",
    "MAX_TRAIN_EPOCHS": str(EPOCHS), "SAVE_EVERY_N_EPOCHS": "1",
    "LR_SCHEDULER": "constant",
    "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False, "SEED": "42",
    "DATASET_MEGAPIXELS": "0.25", "COMPILE_BLOCKS": "Off", "FAMILY_EMA": "Off",
    "VALIDATION_LOSS": True, "VALIDATION_HOLDOUT": True, "VALIDATION_IMAGES": "4",
    "VALIDATION_GROUPS": "2", "VALIDATION_TIMESTEPS": "4", "VALIDATION_SEED": "42",
    "VALIDATION_EARLY_STOP": False, "ADAPTIVE_LR": False,
    "KREA2_LOSS_WATCH": False, "KREA2_PER_IMAGE_LR": False,
    "KREA2_AUTO_RECAPTION": False, "KREA2_WARMUP_LOOK": False, "SAMPLE_ENABLED": False,
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def settings(root,full=False,capture_bank=False,qh_mp=None,precision_retest=False,combined=False,accuracy=False,accuracy_sources=None,accuracy_confirm=False):
    root = Path(root).resolve()
    if type(accuracy_confirm) is not bool or (accuracy_confirm and not accuracy):
        raise ValueError("Invalid confirmation mode")
    if accuracy:
        if full or capture_bank or qh_mp is not None or precision_retest or combined or not isinstance(accuracy_sources,list) or len(accuracy_sources)!=(16 if accuracy_confirm else 32):
            raise ValueError("Conflicting accuracy test or missing reviewed sources")
        return [{**COMMON,"KREA2_TRAINING_METHOD":"Global replay","DATASET_MEGAPIXELS":"1.00",
                 "BUCKET_NO_UPSCALE":False,"BLOCKS_SWAP":"26","FAMILY_PRECISION":"bf16 (full precision)",
                 "VALIDATION_LOSS":False,"VALIDATION_HOLDOUT":False,
                 "__littlebit_case":ACCURACY_CASE,"__littlebit_impl":ACCURACY_IMPLEMENTATION,
                 "__littlebit_accuracy_sources":accuracy_sources,
                 **({"__littlebit_accuracy_confirm":True} if accuracy_confirm else {}),
                 "LORA_NAME":root.name+"-"+ACCURACY_CASE,"LORA_OUTPUT_DIR":str(root/ACCURACY_CASE)}]
    if combined:
        if full or capture_bank or qh_mp is not None or precision_retest:
            raise ValueError("Conflicting combined compression mode")
        return [{**COMMON, **{"KREA2_TRAINING_METHOD":"Global replay","KREA2_SELECTIVE_BLOCK_CHECK":False,
                 "KREA2_SELECTIVE_COMPENSATION":False,"DATASET_MEGAPIXELS":"1.00","BUCKET_NO_UPSCALE":False,
                 "LEARNING_RATE":"0.00045","MAX_TRAIN_EPOCHS":"2","FAMILY_EMA":"0.98 (recommended)",
                 "VALIDATION_GROUPS":"1","BLOCKS_SWAP":"26","FAMILY_PRECISION":"INT8 (8-bit, fastest)",
                 "OPTIMIZER_ARGS":"adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5",
                 "__littlebit_case":COMBINED_CASE,"__littlebit_impl":COMBINED_IMPLEMENTATION,
                 "LORA_NAME":root.name+"-"+COMBINED_CASE,"LORA_OUTPUT_DIR":str(root/COMBINED_CASE)}}]
    if precision_retest:
        if capture_bank or full or qh_mp is not None:
            raise ValueError("Conflicting precision retest mode")
        return [{**COMMON,"__littlebit_case":case,"__littlebit_impl":PRECISION_IMPLEMENTATION,
                 "BLOCKS_SWAP":"0","FAMILY_PRECISION":"INT8 (8-bit, fastest)",
                 "LORA_NAME":root.name+"-"+case,"LORA_OUTPUT_DIR":str(root/case)} for case in PRECISION_CASES]
    if qh_mp is not None:
        if qh_mp not in QH_MPS or capture_bank or full:
            raise ValueError("Invalid QH resolution or conflicting mode")
        return [{**COMMON,"DATASET_MEGAPIXELS":qh_mp,"__littlebit_case":case,
                 "__littlebit_impl":QH_IMPLEMENTATION,"__littlebit_qh_mp":qh_mp,
                 "BLOCKS_SWAP":"0","FAMILY_PRECISION":"INT8 (8-bit, fastest)",
                 "LORA_NAME":root.name+"-"+case,"LORA_OUTPUT_DIR":str(root/case)}
                for case in QH_CASES]
    return [{**COMMON, "__littlebit_case": case, "__littlebit_impl": IMPLEMENTATION,
             **({"__littlebit_capture_bank": True} if capture_bank else {}),
             "BLOCKS_SWAP": "0",
             "FAMILY_PRECISION": "4-bit NF4 (smallest)" if case=="nf4" else "INT8 (8-bit, fastest)",
             "LORA_NAME": root.name + "-" + case, "LORA_OUTPUT_DIR": str(root / case)}
            for case in (("stock",) if capture_bank else (("stock","stock-repeat",*(k for k in LEGACY_CASES if k not in ("stock","stock-repeat"))) if full else SMOKE_CASES))]


def arg(cmd, flag):
    if cmd.count(flag) != 1:
        raise ValueError("Missing or repeated trainer option: " + flag)
    return cmd[cmd.index(flag) + 1]


def require_resolved(cmd, flag, expected):
    """Validate using the native parser's type, not its text formatting."""
    actual = arg(cmd, flag)
    # form.inputs converts NETWORK_ALPHA to float; launch emits "32.0".
    # Integer options remain strict because argparse's int rejects "32.0".
    if flag == "--network_alpha":
        try:
            matches = float(actual) == float(expected)
        except (ValueError, TypeError):
            matches = False
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"Unexpected resolved trainer setting: {flag} (expected {expected}, got {actual})")


def adjust_plan(desc, values, plan, repo, resume=False, inputs=None):
    case = values.get("__littlebit_case")
    if not case or plan.problems:
        return plan
    if values.get("__littlebit_impl")==ACCURACY_IMPLEMENTATION:
        from fizgig.web.fixed_refit_plan import adjust
        return adjust(desc,values,plan,repo,resume,inputs)
    if values.get("__littlebit_impl")==COMBINED_IMPLEMENTATION:
        from fizgig.web.combined_compression_plan import adjust
        return adjust(desc,values,plan,repo,resume)
    try:
        qh=values.get("__littlebit_impl")==QH_IMPLEMENTATION
        retest=values.get("__littlebit_impl")==PRECISION_IMPLEMENTATION
        if retest and (case not in PRECISION_CASES or values.get("__littlebit_capture_bank") or values.get("__littlebit_qh_mp") is not None):
            raise ValueError("Invalid precision retest case")
        qh_mp=values.get("__littlebit_qh_mp")
        if qh and (qh_mp not in QH_MPS or case not in QH_CASES or values.get("__littlebit_capture_bank")):
            raise ValueError("Invalid fixed QH case")
        if not qh and not retest and (values.get("__littlebit_impl") != IMPLEMENTATION or case not in LEGACY_CASES):
            raise ValueError("Old LittleBit queue version; remove the old entries and queue a fresh comparison.")
        if resume or desc.key != "krea2" or case not in CASES:
            raise ValueError("LittleBit comparisons must be fresh Krea2 runs; resume is not supported.")
        fixed={**COMMON,**({"DATASET_MEGAPIXELS":qh_mp} if qh else {})}
        if any(values.get(k) != v for k,v in fixed.items()):
            raise ValueError("LittleBit comparison settings are fixed. Remove and queue again.")
        capture_bank=values.get("__littlebit_capture_bank",False)
        if type(capture_bank) is not bool or (capture_bank and case!="stock"):
            raise ValueError("Calibration bank must be stock-only.")
        initial_swaps = 0
        precision = "nf4" if case=="nf4" else "int8"
        if values.get("FAMILY_PRECISION") != ("4-bit NF4 (smallest)" if case=="nf4" else "INT8 (8-bit, fastest)"):
            raise ValueError("Native precision is fixed by the comparison.")
        if values.get("BLOCKS_SWAP") != str(initial_swaps):
            raise ValueError("Initial block swap setting is fixed by the comparison.")
        stages = [s for s in plan.stages if s.name == "Training"]
        if len(stages) != 1:
            raise ValueError("Expected one native Training stage.")
        stage = stages[0]
        cmd = stage.cmd
        expected = {"--family":"krea2", "--precision":precision,
                    "--network_dim":"32", "--network_alpha":"32", "--seed":"42",
                    "--max_train_epochs":str(EPOCHS), "--optimizer_type":"muon"}
        for flag, val in expected.items():
            require_resolved(cmd, flag, val)
        if any(x in cmd for x in ("--finetune","--resume","--adaptive_lr","--training_adapter",
                                  "--context_lora_path","--sample_prompts","--save_state",
                                  "--save_state_on_train_end","--int8_rotated_backward",
                                  "--train_blocks","--masked_training","--stage_dataset_config","--share_worker",
                                  "--slider_pairs","--slider_prompts","--network_type")):
            raise ValueError("Conflicting trainer option in LittleBit comparison.")
        if not tomllib.loads(plan.dataset_toml).get("general",{}).get("holdout_file"):
            raise ValueError("Comparison needs an actual validation holdout. Use a larger dataset.")
        resolved_swaps = int(arg(cmd, "--blocks_to_swap")) if "--blocks_to_swap" in cmd else 0
        if resolved_swaps != initial_swaps:
            raise ValueError("Unexpected resolved block swap setting")
        if "--blocks_to_swap" not in cmd:
            cmd += ["--blocks_to_swap", "0"]
        # Keep full activation checkpointing fixed across all swap counts.
        if "--gradient_checkpointing" in cmd:
            cmd[cmd.index("--gradient_checkpointing")+1] = "on"
        else:
            cmd += ["--gradient_checkpointing", "on"]
        # Freeze allocator recovery and classic block swap identically in every arm.
        cmd[:] = [x for x in cmd if x not in ("--send_only_force","--send_only_swap","--no-send_only_swap",
                        "--auto_reclaim_vram","--no-auto_reclaim_vram","--background_loading","--no-background_loading")]
        cmd += ["--no-auto_reclaim_vram", "--no-send_only_swap", "--no-background_loading"]
        if "--ema_decay" in cmd:
            cmd[cmd.index("--ema_decay")+1] = "0"
        else:
            cmd += ["--ema_decay","0"]
        raw = Path(arg(cmd,"--dit")).resolve()
        if not raw.is_file() or raw.suffix.lower() != ".safetensors":
            raise ValueError("Select the original Krea2 Raw BF16 safetensors in Preferences.")
        out = Path(arg(cmd,"--output_dir")).resolve()
        root = out.parent
        name = arg(cmd,"--output_name")
        if out.name != case or name != root.name + "-" + case:
            raise ValueError("Invalid comparison output identity.")
        archive = out / "compact.safetensors"
        prepare = Path(repo) / "scripts/research/krea2_littlebit/prepare_case.py"
        prep_cmd = [cmd[0],str(prepare),"--raw",str(raw),
                    "--case",case,"--out",str(out),"--dataset",arg(cmd,"--dataset_config")]
        from fizgig.families.launch import Stage
        if retest:
            prep_cmd=[cmd[0],str(prepare.with_name("prepare_precision_retest.py")),"--raw",str(raw),
                      "--case",case,"--out",str(out),"--dataset",arg(cmd,"--dataset_config"),
                      "--archives",str(Path(repo)/"output_loras")]
        elif qh and case!="stock":
            prep_cmd=[cmd[0],str(prepare.with_name("qh_reuse.py")),"--raw",str(raw),
                      "--case",case,"--out",str(out),"--dataset",arg(cmd,"--dataset_config"),
                      "--archives",str(Path(repo)/"output_loras")]
        plan.stages.insert(0, Stage("Matched precision archive preparation" if retest else "Verify prepared archive" if qh else "LittleBit projection screen",prep_cmd))
        if case=="stock" and retest:
            plan.stages.insert(0,Stage("Binary codec and precision CUDA preflight",[cmd[0],str(prepare.with_name("precision_preflight.py")),
                "--repo",str(repo),"--out",str(out/"cuda-equivalence.json")]))
        if case=="stock" and not capture_bank and not qh and not retest:
            plan.stages.insert(0,Stage("CUDA packed swap equivalence", [cmd[0],str(prepare.with_name("cuda_equivalence.py")),
                "--repo",str(repo),"--out",str(out/"cuda-equivalence.json")]))
        stock_name = root.name + "-stock"
        stock = root / "stock"
        worker = [cmd[0],str(prepare.with_name("fit_queue.py")),"--repo",str(repo),"--case",case]
        if qh or (retest and case=="stock"):
            worker += ["--qh-smart-fit"]
        if retest:
            worker += ["--muon-precision","fp32" if case.endswith("-fp32") else "native"]
        if capture_bank:
            worker += ["--capture-bank"]
        if case not in ("stock","stock-repeat","nf4","stock-fp32"):
            worker += ["--archive",str(archive)]
        if case != "stock":
            worker += ["--stock-trace",str(stock/"trace.json")]
        if (retest and case!="stock") or (not qh and case in ("stock-repeat","q6-had")):
            worker += ["--match-stock-swaps",str(stock/"fit-report.json")]
        stage.cmd = [*worker,"--",*cmd[2:]]
        if case=="stock-repeat":
            plan.stages.append(Stage("Stock repeatability report",[cmd[0],str(prepare.with_name("repeat_report.py")),
                "--stock",str(stock),"--repeat",str(out),"--out",str(out/"repeatability.json")]))
        if case not in ("stock","stock-repeat"):
            deployments=[("int8",SWAPS,"transfer.json")] if qh or retest else [("int8",SWAPS,"transfer.json"),("bf16",RAW_SWAPS,"transfer-bf16.json")]
            if case=="q6-had" and not qh: deployments.append(("compact",SWAPS,"transfer-compact.json"))
            for deployment,swaps,filename in deployments:
                plan.stages.append(Stage(f"Development transfer on {deployment}", [
                    cmd[0],str(prepare.with_name("native_runner.py")),"evaluate","--repo",str(repo),"--dit",str(raw),
                    "--snapshot",str(stock/f".fizgig_val_{stock_name}.pt"),
                    "--stock-lora",str(stock/f"{stock_name}.safetensors"),
                    "--compressed-lora",str(out/f"{name}.safetensors"),
                    "--out",str(out/filename),"--deployment",deployment,"--swaps",str(swaps),
                    "--split","development","--paired-horizons",*(["--archive",str(archive)] if deployment=="compact" else [])]))
        if case=="q6-had" and not qh:
            plan.stages.append(Stage("Separate common-swap and residency timing", [
                cmd[0],str(prepare.with_name("performance.py")),"--repo",str(repo),"--archive",str(archive),
                "--stock",str(stock),"--candidate",str(out),"--out",str(out/"clean-performance.json"),"--",*cmd[2:]]))
        if retest:
            plan.console.append(f"[Precision retest] {case}: 28 attention-K projections only; all other base weights native INT8; rank32, 0.25MP, one epoch; matched stock swaps and data; no runtime optimization changes.")
        elif qh:
            plan.console.append(f"[QH training] {case}: {qh_mp} MP, rank32, one epoch or 200 updates; VRAM-aware fresh swap sweep; stock-base development transfer.")
        elif capture_bank:
            plan.console.append("[LB-H3] Stock capture only: 80 unique training images, 32 valid token rows, three projections. Use 100+ distinct images.")
        else:
            plan.console.append(f"[LittleBit test] {case}: one epoch or 200 updates; matched common swaps for Q6; no retention cutoff.")
    except (ValueError, OSError, TypeError) as e:
        plan.problems.append(str(e))
    return plan


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def create(root, folder, configs):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/"littlebit-report.json",{"dataset":folder,"scope":"research feasibility","implementation":configs[0]["__littlebit_impl"],
        "cases":{v["__littlebit_case"]:{"status":"queued","settings":v} for v in configs}})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def precision_queue_problem(values):
    """Require ordered completion and fresh output before starting a dependent arm.
    Called by the actual queue starter, not by the initial UI plan preview.
    """
    if (values or {}).get("__littlebit_impl")==ACCURACY_IMPLEMENTATION:
        out=Path(values["LORA_OUTPUT_DIR"])
        data=read_json(out.parent/"littlebit-report.json")
        if (not data or data.get("implementation")!=ACCURACY_IMPLEMENTATION
            or data.get("cases",{}).get(ACCURACY_CASE,{}).get("status")!="queued"
            or (out/"reviewed-sources.json").exists() or (out/"accuracy-suite-report.json").exists()):
            return "Accuracy queue already started or manifest missing; queue a fresh run."
        return ""
    if (values or {}).get("__littlebit_impl")==COMBINED_IMPLEMENTATION:
        out=Path(values["LORA_OUTPUT_DIR"])
        if (out/"compression-suite-report.json").exists(): return "Combined suite already started; queue a fresh run."
        return ""
    if (values or {}).get("__littlebit_impl")!=PRECISION_IMPLEMENTATION:
        return ""
    case=values.get("__littlebit_case")
    if case not in PRECISION_CASES:
        return "Unknown precision retest case."
    out=Path(values["LORA_OUTPUT_DIR"])
    root=out.parent
    report=read_json(root/"littlebit-report.json")
    if not report or report.get("implementation")!=PRECISION_IMPLEMENTATION or set(report.get("cases",{}))!=set(PRECISION_CASES):
        return "Precision retest manifest missing or outdated. Queue a fresh comparison."
    if report["cases"][case]["status"]!="queued":
        return f"{case} already started or ended; use a fresh comparison, not a repeated arm."
    for prior in PRECISION_CASES[:PRECISION_CASES.index(case)]:
        if report["cases"][prior]["status"]!="finished":
            return f"Precision retest requires {prior} to finish first (current status: {report['cases'][prior]['status']}). Inspect its log."
    if (out/"prepare.json").exists() or (out/"fit_attempts").exists() or (out/"compact.safetensors").exists():
        return f"{case} has prior attempt files; start a fresh comparison to avoid mixing results."
    return ""


def precision_completion_problem(case,entry,cases):
    """Successful process exits alone are not enough to publish a matched result."""
    prep=entry.get("preparation") or {}
    fit=entry.get("fit") or {}
    trace=entry.get("trace") or {}
    worker=next((a.get("worker",{}) for a in fit.get("attempts",[]) if a.get("status")=="finished"),{})
    want="fp32" if case.endswith("-fp32") else "native"
    if fit.get("status")!="finished" or worker.get("status")!="finished" or worker.get("muon_precision")!=want:
        return "Missing successful matched precision training worker."
    if not trace.get("completed_updates") or len(trace.get("steps",[]))!=trace["completed_updates"]:
        return "Missing complete paired training trace."
    if not worker.get("optimizer_groups"):
        return "Missing actual optimizer configuration."
    if case=="stock":
        gate=entry.get("cuda_equivalence") or {}
        if prep.get("status")!="stock_verified" or set(prep.get("shared_archives",{}))!={"q4-had","lb1-r512","lb2-r512"}:
            return "Missing shared archive preparation."
        if gate.get("status")!="passed" or len(gate.get("arms",{}))!=6:
            return "Incomplete numerical preflight."
        return ""
    stock=cases["stock"]
    sp=stock.get("preparation") or {}
    sf=stock.get("fit") or {}
    st=stock.get("trace") or {}
    sw=next((a.get("worker",{}) for a in sf.get("attempts",[]) if a.get("status")=="finished"),{})
    if (prep.get("raw_sha256")!=sp.get("raw_sha256") or prep.get("holdout_sha256")!=sp.get("holdout_sha256")
        or fit.get("selected_swaps")!=sf.get("selected_swaps") or worker.get("optimizer_groups")!=sw.get("optimizer_groups")
        or trace.get("initial_sha256")!=st.get("initial_sha256") or trace.get("completed_updates")!=st.get("completed_updates")
        or [r.get("input_sha256") for r in trace["steps"]]!=[r.get("input_sha256") for r in st.get("steps",[])]):
        return "Raw base, holdout, swaps, optimizer or paired input schedule differs from stock."
    base=case.removesuffix("-fp32")
    if base=="stock":
        if prep.get("status")!="native_control": return "Invalid stock FP32 preparation."
    elif (prep.get("status")!="ready" or prep.get("archive_sha256")!=sp.get("shared_archives",{}).get(base,{}).get("archive_sha256")):
        return "Compressed arm does not match the shared verified archive."
    transfer=entry.get("transfer") or {}
    if (transfer.get("completed_updates")!=trace["completed_updates"] or transfer.get("source_sha256")!=sp.get("raw_sha256")
        or transfer.get("deployment")!="int8" or transfer.get("split")!="development"):
        return "Missing or inconsistent stock-base transfer evaluation."
    return ""


def update(values, status, log=None):
    case = (values or {}).get("__littlebit_case")
    if case==ACCURACY_CASE and values.get("__littlebit_impl")==ACCURACY_IMPLEMENTATION:
        out=Path(values["LORA_OUTPUT_DIR"]); root=out.parent
        data=read_json(root/"littlebit-report.json")
        if not data or case not in data.get("cases",{}): return "failed"
        suite=read_json(out/"accuracy-suite-report.json")
        if status=="finished" and (not suite or suite.get("status")!="completed" or suite.get("promotion_allowed") is not False):
            status="failed"
        data["cases"][case].update(status=status,suite=suite)
        atomic_json(root/"littlebit-report.json",data)
        if log and Path(log).is_file():
            out.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(log,out/"run.log")
        if out.is_dir():
            tmp=out/"accuracy-suite-results.tmp"
            with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
                z.write(root/"littlebit-report.json","littlebit-report.json")
                for p in sorted(out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".log",".toml"):
                        z.write(p,str(p.relative_to(out)))
            os.replace(tmp,out/"accuracy-suite-results.zip")
        return status
    if case==COMBINED_CASE and values.get("__littlebit_impl")==COMBINED_IMPLEMENTATION:
        out=Path(values["LORA_OUTPUT_DIR"])
        root=out.parent
        data=read_json(root/"littlebit-report.json")
        if not data: return "failed"
        suite=read_json(out/"compression-suite-report.json")
        if status=="finished" and (not suite or suite.get("status") not in ("completed","no_qualifying_candidate")):
            status="failed"
        data["cases"][case].update(status=status,suite=suite)
        atomic_json(root/"littlebit-report.json",data)
        return status
    if case not in CASES:
        return
    out = Path(values["LORA_OUTPUT_DIR"])
    root = out.parent
    report = root/"littlebit-report.json"
    data = read_json(report)
    if not data or case not in data["cases"]:
        return
    entry = data["cases"][case]
    preparation = read_json(out/"prepare.json")
    if preparation is not None:
        entry["preparation"] = preparation
        if preparation.get("status") == "rejected":
            status = "screen_rejected"
        elif preparation.get("status") == "blocked":
            status = "blocked"
    entry["status"] = status
    entry["transfer"] = read_json(out/"transfer.json")
    entry["transfer_bf16"] = read_json(out/"transfer-bf16.json")
    entry["transfer_compact"] = read_json(out/"transfer-compact.json")
    entry["cuda_equivalence"] = read_json(out/"cuda-equivalence.json")
    entry["repeatability"] = read_json(out/"repeatability.json")
    entry["clean_performance"] = read_json(out/"clean-performance.json")
    entry["trace"] = read_json(out/"trace.json")
    if values.get("__littlebit_capture_bank"):
        entry["capture_bank"] = read_json(out/"capture-bank.json")
    entry["fit"] = read_json(out/"fit-report.json")
    entry["selected_swaps"] = (entry["fit"] or {}).get("selected_swaps")
    for p in out.glob(".perf_*.json"):
        entry["performance"] = read_json(p)
    if data.get("implementation")==PRECISION_IMPLEMENTATION and status=="finished":
        problem=precision_completion_problem(case,entry,data["cases"])
        if problem:
            entry.update(status="failed",completion_error=problem)
    if log and Path(log).is_file():
        out.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(log,out/"run.log")
    atomic_json(report,data)
    lines = []
    for label,row in data["cases"].items():
        lines.append(f"=== {label}: {row['status']} ===\n")
        if row.get("fit"):
            lines.append(json.dumps(row["fit"],indent=2)+"\n")
        if row.get("transfer"):
            lines.append(json.dumps(row["transfer"],indent=2)+"\n")
        if row.get("transfer_bf16"):
            lines.append(json.dumps(row["transfer_bf16"],indent=2)+"\n")
        if row.get("transfer_compact"):
            lines.append(json.dumps(row["transfer_compact"],indent=2)+"\n")
        if row.get("clean_performance"):
            lines.append(json.dumps(row["clean_performance"],indent=2)+"\n")
        p = root/label/"run.log"
        if p.is_file():
            lines.append(p.read_text(encoding="utf-8",errors="replace")+"\n")
    (root/"littlebit-comparison.log").write_text("\n".join(lines),encoding="utf-8")
    terminal = {"finished","failed","screen_rejected","blocked","stopped"}
    complete=all(r["status"] in terminal for r in data["cases"].values())
    precision=data.get("implementation")==PRECISION_IMPLEMENTATION
    if complete or precision:
        # Keep a usable diagnostic ZIP after every retest arm, including failures.
        # An incomplete group is explicitly named partial; never imply success.
        target=root/("littlebit-results.zip" if complete else "littlebit-partial-results.zip")
        tmp=target.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for p in (report,root/"littlebit-comparison.log"):
                z.write(p,p.name)
            for label in data["cases"]:
                for p in (root/label).glob("*"):
                    if p.is_file() and p.suffix in (".json",".log"):
                        z.write(p,str(p.relative_to(root)))
            if precision:
                for p in (root/"_precision_archives").glob("*/prepare.json"):
                    z.write(p,str(p.relative_to(root)))
        os.replace(tmp,target)
    return entry["status"]
