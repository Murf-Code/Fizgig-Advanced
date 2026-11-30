"""One consolidated six-arm replay run, followed by bounded Muon-ME residency probes."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import tomllib
import zipfile

from fit_queue import atomic_json,arg,set_arg,OOM_EXIT
from combined_worker import BASES,OPTIMIZERS,LR,OPT_ARGS
from research_trace import fingerprint
import native_codec as codec

COMMON_SWAPS=26
DESCENT=(22,18,14,10,6,2,0)
PROBE_UPDATES=8
MIN_FREE=512*2**20
SLOW_RATIO=1.5


def commands(template,folder,holdout,base,opt,swaps,limit):
    args=list(template)
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    cfg=Path(arg(args,"--dataset_config"))
    text=cfg.read_text(encoding="utf-8")
    hold=folder/"holdout.json"
    hold.write_bytes(holdout)
    text,n=re.subn(r"(?m)^holdout_file\s*=\s*[^\n]*$",lambda _: "holdout_file = "+json.dumps(hold.as_posix()),text)
    if n!=1: raise ValueError("exactly one holdout_file required")
    local=folder/"dataset.toml"
    local.write_text(text,encoding="utf-8")
    for flag,value in (("--output_dir",folder),("--output_name","adapter"),("--dataset_config",local),
        ("--optimizer_type",opt),("--optimizer_args",OPT_ARGS+(" chunk_memory_mib=128" if opt=="muon_me" else "")),
        ("--blocks_to_swap",swaps)):
        set_arg(args,flag,value)
    return args


def stream(cmd,log,cwd):
    with log.open("w",encoding="utf-8") as out:
        with subprocess.Popen(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    out.write(line); out.flush()
                return proc.wait()
            except BaseException:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise


def run(a,template):
    import torch
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    report_file=out/"compression-suite-report.json"
    if report_file.exists(): raise FileExistsError(report_file)
    prep=json.loads(a.prepared.read_text(encoding="utf-8"))
    if prep.get("status")!="completed" or prep.get("protocol")!="compression-closeout-v1":
        raise ValueError("completed compression preparation required")
    raw=Path(arg(template,"--dit"))
    if codec.sha256(raw)!=prep["raw_sha256"]: raise ValueError("raw source mismatch")
    archives={"q4-had":prep["q4"],"qh-overlay3":prep["hybrid"]}
    for row in archives.values():
        if codec.sha256(row["file"])!=row["sha256"]: raise ValueError("prepared archive mismatch")
    config=Path(arg(template,"--dataset_config"))
    hold=Path(tomllib.loads(config.read_text(encoding="utf-8"))["general"]["holdout_file"])
    hold_bytes=hold.read_bytes()
    if not json.loads(hold_bytes).get("paths"): raise ValueError("validation holdout required")
    if any(flag not in template for flag in ("--optimizer_type","--optimizer_args","--blocks_to_swap",
                                             "--validation_loss","--dataset_config")):
        raise ValueError("incomplete native trainer plan")
    report={"status":"running","protocol":"compression-suite-v1","raw_sha256":prep["raw_sha256"],
            "archives":archives,"common_swaps":COMMON_SWAPS,"rank":32,"target_mp":1,"epochs":2,
            "lr":LR,"ema":.98,"global_replay":True,"selective":False,"vae_parking":"enabled if loaded; samples disabled",
            "holdout_sha256":codec.sha256(hold),"dataset_sha256":codec.sha256(config),"arms":{},"probes":{},
            "transfer":{},"probe_updates":PROBE_UPDATES,"probe_schedule":list(DESCENT),
            "probe_gate":{"minimum_step_end_free_bytes":MIN_FREE,"max_median_ratio":SLOW_RATIO},
            "revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.repo,text=True).strip()}
    start=time.monotonic()
    def save():
        report["seconds"]=time.monotonic()-start
        atomic_json(report_file,report)
    save()
    script=Path(__file__).with_name("combined_worker.py")
    reference=None
    snapshot=None
    ref_snapshot_hash=None
    def attempt(folder,base,opt,swaps,limit):
        args=commands(template,folder,hold_bytes,base,opt,swaps,limit)
        result=folder/"attempt.json"
        cmd=[sys.executable,"-u",str(script),"--repo",str(a.repo),"--base",base,"--optimizer",opt,
             "--raw-sha",prep["raw_sha256"],"--result",str(result),"--limit",str(limit)]
        if base in archives:
            row=archives[base]
            cmd.extend(["--archive",row["file"],"--archive-sha",row["sha256"]])
        if reference: cmd.extend(["--reference",str(reference)])
        print(f"\n=== {base} / {opt} / {swaps} swaps / {'8-update probe' if limit else '2 epochs'} ===",flush=True)
        rc=stream([*cmd,"--",*args],folder/"run.log",a.repo)
        rec=json.loads(result.read_text(encoding="utf-8")) if result.is_file() else {}
        rec.update(returncode=rc,directory=str(folder))
        if rc==OOM_EXIT and rec.get("status")=="cuda_oom":
            return rec
        if rc or rec.get("status")!="finished":
            rec["status"]="failed"
            return rec
        trace=folder/"combined-trace.json"
        snap=folder/".fizgig_val_adapter.pt"
        if not trace.is_file() or not snap.is_file(): raise RuntimeError("missing worker trace/holdout")
        rec["trace_sha256"]=codec.sha256(trace)
        rec["snapshot_fingerprint"]=fingerprint(torch.load(snap,map_location="cpu",weights_only=True))
        if ref_snapshot_hash and rec["snapshot_fingerprint"]!=ref_snapshot_hash:
            raise ValueError("paired fixed holdout snapshot mismatch")
        if not limit and rec["completed_updates"]<2:
            raise RuntimeError("missing real updates")
        return rec
    try:
        for i,(base,opt) in enumerate(((b,o) for b in BASES for o in OPTIMIZERS),1):
            label=base+"-"+opt
            print(f"[compression suite] Common arm {i}/6",flush=True)
            folder=out/label
            report["arms"][label]={"status":"running"}
            save()
            row=attempt(folder,base,opt,COMMON_SWAPS,0)
            report["arms"][label]=row
            save()
            if row["status"]!="finished":
                if not reference or row["status"]!="cuda_oom": raise RuntimeError("common arm failed: "+label)
                continue
            if reference is None:
                reference=folder/"combined-trace.json"
                snapshot=folder/".fizgig_val_adapter.pt"
                ref_snapshot_hash=row["snapshot_fingerprint"]
        # Evaluate portable EMA exports on common original stock bases, once each.
        adapters={k:str(Path(v["directory"])/"adapter.safetensors") for k,v in report["arms"].items() if v["status"]=="finished"}
        manifest=out/"transfer-input.json"
        atomic_json(manifest,{"raw":str(raw.resolve()),"raw_sha256":prep["raw_sha256"],"snapshot":str(snapshot),
                              "adapters":adapters,"snapshot_fingerprint":ref_snapshot_hash})
        for precision in ("int8","bf16"):
            dest=out/("transfer-"+precision+".json")
            cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_transfer.py")),
                 "--repo",str(a.repo),"--manifest",str(manifest),"--precision",precision,"--out",str(dest)]
            rc=stream(cmd,out/("transfer-"+precision+".log"),a.repo)
            report["transfer"][precision]=json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else {"status":"failed"}
            save()
            if rc or report["transfer"][precision].get("status")!="finished":
                raise RuntimeError("common transfer evaluation failed: "+precision)
        if not a.common_only:
            for base in BASES:
                label=base+"-muon_me"
                common=report["arms"][label]
                rows=report["probes"][label]=[]
                if common.get("status")!="finished": continue
                best=COMMON_SWAPS
                if common["minimum_step_end_free_bytes"]<MIN_FREE:
                    common["descent_stop"]="common step-end sampled free below reserve"
                    common["lowest_successful_tested_swaps"]=best
                    save(); continue
                for swaps in DESCENT:
                    folder=out/(label+f"-probe-{swaps:02d}")
                    rec=attempt(folder,base,"muon_me",swaps,PROBE_UPDATES)
                    rows.append(rec)
                    save()
                    if rec["status"]=="cuda_oom": break
                    if rec["status"]!="finished": raise RuntimeError("non-OOM probe failure: "+label)
                    if rec["minimum_step_end_free_bytes"]<MIN_FREE:
                        rec["qualification"]="sampled step-end headroom below reserve"
                        break
                    if rec["median_step_seconds"]>SLOW_RATIO*common["median_step_seconds"]:
                        rec["qualification"]="slowdown threshold"
                        break
                    rec["qualification"]="short probe passed"
                    best=swaps
                    save()
                common["lowest_successful_tested_swaps"]=best
                save()
        report["status"]="completed" if all(v["status"]=="finished" for v in report["arms"].values()) else "completed_with_oom"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc))
        raise
    finally:
        if codec.sha256(raw)!=prep["raw_sha256"]:
            report.update(status="error",error="raw source changed")
        save()
        # Parent owns the original holdout; subprocesses only clear their copies.
        sys.path.insert(0,str(a.repo/"src"))
        from fizgig.training import holdout
        holdout.give_back(str(hold))
        bundle=out/"compression-suite-results.zip"
        with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix in (".json",".log",".toml") and p!=bundle:
                    z.write(p,str(p.relative_to(out)))
        print("Results bundle:",bundle,flush=True)
    return int(report["status"] not in ("completed","completed_with_oom"))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--prepared",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--common-only",action="store_true")
    argv=sys.argv[1:]; cut=argv.index("--")
    a=ap.parse_args(argv[:cut])
    return run(a,argv[cut+1:])

if __name__=="__main__":
    sys.exit(main())
