"""Fresh-process GPU residency sweep for a single fixed compressed LoRA case."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

SWAP_STEPS = (0, 4, 8, 12, 16, 20, 22, 24, 26)
OOM_EXIT = 86

def probe_single_gpu():
    """No CUDA context in the parent; ambiguous/missing devices use normal sweep."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,"0") or os.environ.get("FIZGIG_SIM_VRAM_GB"):
        return None
    try:
        result=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total",
                               "--format=csv,noheader,nounits"],
                              capture_output=True,text=True,timeout=5,check=True)
        rows=[line.rsplit(",",1) for line in result.stdout.splitlines() if line.strip()]
        if len(rows)==1 and len(rows[0])==2:
            return {"name":rows[0][0].strip(),"total_mib":int(rows[0][1].strip())}
    except (OSError,subprocess.SubprocessError,ValueError):
        pass
    return None

def qh_schedule(case,gpu):
    """Use conservative 4070 Ti headroom starts; preserve other GPU schedules."""
    if case not in ("stock","q6-had","q4-had","qh3","qh-mix25","qh2"):
        raise ValueError("Unknown QH case")
    known=bool(gpu and gpu["name"]=="NVIDIA GeForce RTX 4070 Ti"
               and 12000<=gpu["total_mib"]<=12300)
    # The first full-size pilot suffered multi-minute updates even without OOM.
    # Prefer more headroom on this GPU; these are conservative hypotheses,
    # not measured optimal counts. Do not change unrelated GPU schedules.
    start={"stock":22,"q6-had":20,"q4-had":12,"qh3":8,
           "qh-mix25":4,"qh2":4}[case] if known else 0
    schedule=tuple(n for n in SWAP_STEPS if n>=start)
    policy={"name":"qh-headroom-v2","gpu":gpu,"start_swaps":start,
            "skipped_lower_counts":[n for n in SWAP_STEPS if n<start],
            "reason":("Conservative 4070 Ti headroom after severe non-OOM pilot slowdowns; "
                      "proposed starts, not measured optimal counts") if known else
                     "Zero-first for unknown or other GPU",
            "minimum_scope":"first successful count on tested schedule only"}
    return schedule,policy


def arg(cmd, flag):
    if cmd.count(flag) != 1 or cmd.index(flag) + 1 == len(cmd):
        raise ValueError(f"Expected one {flag}")
    return cmd[cmd.index(flag) + 1]


def set_arg(cmd, flag, value):
    arg(cmd, flag)
    cmd[cmd.index(flag) + 1] = str(value)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def run_sweep(command, out, launch=subprocess.run, schedule=None, policy=None):
    """Train from scratch at each tested swap count; retry only explicit CUDA OOM.

    command invokes the native worker and ends in -- followed by trainer flags.
    Failed attempts are isolated; only completed output files are published.
    """
    cut = command.index("--")
    head, original = command[:cut], command[cut+1:]
    out = Path(out).resolve()
    if Path(arg(original, "--output_dir")).resolve() != out:
        raise ValueError("Output directory mismatch")
    if any(x in original for x in ("--resume", "--finetune", "--stage_dataset_config")):
        raise ValueError("Only fresh fixed LoRA comparisons are supported")
    config = Path(arg(original, "--dataset_config"))
    config_text = config.read_text(encoding="utf-8")
    hold = Path(tomllib.loads(config_text)["general"]["holdout_file"])
    hold_bytes = hold.read_bytes()
    if not json.loads(hold_bytes).get("paths"):
        raise ValueError("Missing validation holdout")
    name = arg(original, "--output_name")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid output name")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "fit_attempts"
    work.mkdir(exist_ok=False)
    report = out / "fit-report.json"
    if schedule is None:
        schedule = (0,) if "--precision" in original and arg(original,"--precision")=="nf4" else SWAP_STEPS
    if not schedule or any(n not in SWAP_STEPS for n in schedule):
        raise ValueError("invalid tested swap schedule")
    (work/"holdout-original.json").write_bytes(hold_bytes)
    info = {"schedule": list(schedule), "attempts": [], "selected_swaps": None,
            "status": "running"}
    if policy is not None:
        info["residency_policy"]=policy
        print(f"[QH fit] {policy['reason']}; testing {list(schedule)}",flush=True)
    atomic_json(report, info)
    try:
        for swaps in schedule:
            folder = work / f"swap-{swaps:02d}"
            folder.mkdir()
            attempt_hold = folder / "holdout.json"
            attempt_hold.write_bytes(hold_bytes)
            # The native trainer returns holdout images on exit. Keep its list
            # isolated per attempt, while retaining original dataset/cache paths.
            line = "holdout_file = " + json.dumps(attempt_hold.as_posix(), ensure_ascii=False)
            text, n = re.subn(r"(?m)^holdout_file\s*=\s*[^\n]*$", lambda _: line, config_text)
            if n != 1:
                raise ValueError("Expected one holdout_file in generated dataset TOML")
            attempt_config = folder / "dataset.toml"
            attempt_config.write_text(text, encoding="utf-8")
            args = list(original)
            set_arg(args, "--blocks_to_swap", swaps)
            set_arg(args, "--output_dir", folder)
            set_arg(args, "--dataset_config", attempt_config)
            metrics = folder / "attempt.json"
            row = {"swaps": swaps, "status": "running", "directory": str(folder)}
            info["attempts"].append(row)
            atomic_json(report, info)
            print(f"[LittleBit fit] Trying {swaps} swapped blocks, fresh seed and optimizer", flush=True)
            started = time.monotonic()
            proc = launch([*head, "--attempt-result", str(metrics), "--", *args])
            row.update(exit_code=proc.returncode, seconds=time.monotonic()-started)
            worker = json.loads(metrics.read_text(encoding="utf-8")) if metrics.is_file() else {}
            row["worker"] = worker
            if proc.returncode == OOM_EXIT and worker.get("status") == "cuda_oom":
                row["status"] = "cuda_oom"
                atomic_json(report, info)
                print(f"[LittleBit fit] CUDA OOM at {swaps} swaps; trying next count", flush=True)
                continue
            if proc.returncode != 0 or worker.get("status") != "finished":
                row["status"] = "failed"
                info["status"] = "failed"
                atomic_json(report, info)
                return proc.returncode or 1
            final = folder / (name + ".safetensors")
            snapshot = folder / (".fizgig_val_" + name + ".pt")
            if not final.is_file() or not snapshot.is_file():
                row["status"] = "incomplete"
                raise RuntimeError("Worker finished without final LoRA and validation snapshot")
            # Keep failed attempts private. Publish successful training artifacts
            # (not the attempt's private configuration, status or holdout list).
            for src in folder.iterdir():
                if src.is_file() and src.name not in ("attempt.json", "dataset.toml", "holdout.json"):
                    dest = out / src.name
                    if dest.exists():
                        raise FileExistsError(dest)
                    try:
                        os.link(src,dest)
                    except OSError:
                        shutil.copy2(src, dest)
            row["status"] = "finished"
            info.update(status="finished", selected_swaps=swaps)
            atomic_json(report, info)
            print(f"[LittleBit fit] Completed training at {swaps} swapped blocks", flush=True)
            return 0
        info["status"] = "all_cuda_oom"
        atomic_json(report, info)
        return OOM_EXIT
    except BaseException:
        info["status"] = "failed"
        atomic_json(report, info)
        raise
    finally:
        # The original generated holdout is not handed to the worker. Return
        # these pictures once the whole sweep ends, as the ordinary trainer does.
        from fizgig.training import holdout
        holdout.give_back(str(hold))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--case", default="legacy")
    p.add_argument("--stock-trace", type=Path)
    p.add_argument("--capture-bank",action="store_true")
    p.add_argument("--muon-precision",choices=("native","fp32"))
    p.add_argument("--match-stock-swaps",type=Path)
    p.add_argument("--qh-smart-fit",action="store_true")
    argv = sys.argv[1:]
    cut = argv.index("--")
    a = p.parse_args(argv[:cut])
    args = argv[cut+1:]
    sys.path.insert(0, str(a.repo.resolve() / "src"))
    runner = Path(__file__).with_name("native_runner.py")
    command = [sys.executable, str(runner), "train", "--repo", str(a.repo), "--case", a.case]
    if a.muon_precision:
        command += ["--muon-precision",a.muon_precision]
    if a.archive:
        command += ["--archive",str(a.archive)]
    if a.stock_trace:
        command += ["--stock-trace",str(a.stock_trace)]
    if a.capture_bank:
        if a.case!="stock" or a.archive or a.stock_trace or a.match_stock_swaps or a.qh_smart_fit:
            raise ValueError("capture bank requires a fresh stock-only run")
        command += ["--capture-bank"]
    command += ["--",*args]
    schedule=None
    policy=None
    if a.qh_smart_fit:
        if a.match_stock_swaps:
            p.error("QH smart fit cannot be combined with matched stock swaps")
        schedule,policy=qh_schedule(a.case,probe_single_gpu())
    if a.match_stock_swaps:
        ref=json.loads(a.match_stock_swaps.read_text(encoding="utf-8"))
        if ref.get("status")!="finished" or ref.get("selected_swaps") not in SWAP_STEPS:
            raise ValueError("completed stock fit report required")
        schedule=(ref["selected_swaps"],)
    sys.exit(run_sweep(command, arg(args, "--output_dir"),schedule=schedule,policy=policy))


if __name__ == "__main__":
    main()
