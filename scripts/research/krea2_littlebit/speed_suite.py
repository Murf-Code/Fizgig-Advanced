"""Bounded saved-model speed gate; never launch a multi-epoch quality run."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import tomllib
import zipfile
import native_codec as codec
import q4_execution as ex
from compression_suite import commands,stream
from fit_queue import atomic_json,arg,OOM_EXIT

LIMIT=10
RATIO=1.10
MIN_FREE=512*2**20


def qualified(row,baseline):
    return (math.isfinite(baseline) and baseline>0 and row.get("status")=="finished" and
            row.get("completed_updates")==LIMIT and row.get("minimum_step_end_free_bytes",0)>=MIN_FREE and
            0<row.get("median_step_seconds",float("inf"))<=RATIO*baseline)


def run(a,template):
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    report_path=out/"compression-suite-report.json"
    if report_path.exists(): raise FileExistsError(report_path)
    prep=json.loads(a.prepared.read_text(encoding="utf-8"))
    execution=json.loads((a.execution/"execution-report.json").read_text(encoding="utf-8"))
    raw=Path(arg(template,"--dit"))
    config=Path(arg(template,"--dataset_config"))
    hold=Path(tomllib.loads(config.read_text(encoding="utf-8"))["general"]["holdout_file"])
    hold_bytes=hold.read_bytes()
    if not json.loads(hold_bytes).get("paths"): raise ValueError("actual holdout required")
    if (prep.get("status")!="completed" or execution.get("status")!="completed" or
        execution.get("protocol")!=ex.NAME or execution.get("raw_sha256")!=prep["raw_sha256"] or
        execution.get("source_sha256")!=prep["q4"]["sha256"]): raise ValueError("preparation mismatch")
    report={"status":"running","protocol":"compression-speed-v2","arms":{},"qualified":[],
            "limit":LIMIT,"warmup_updates":2,"ratio":RATIO,"minimum_free":MIN_FREE,
            "raw_sha256":prep["raw_sha256"],"revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.repo,text=True).strip()}
    start=time.monotonic()
    reference=None
    archives={ex.NAME:{"file":str(a.execution/"q4-execution.safetensors"),"sha256":execution["archive_sha256"]},
              "qh-overlay3":prep["hybrid"]}
    def save():
        report["seconds"]=time.monotonic()-start
        atomic_json(report_path,report)
    def attempt(label,base,mode,swap):
        folder=out/label
        args=commands(template,folder,hold_bytes,base,"muon_me",swap,LIMIT)
        dest=folder/"attempt.json"
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),"--repo",str(a.repo),
             "--base",base,"--optimizer","muon_me","--raw-sha",prep["raw_sha256"],"--result",str(dest),"--limit",str(LIMIT)]
        if base in archives:
            rec=archives[base]
            cmd+=["--archive",rec["file"],"--archive-sha",rec["sha256"],"--speed-mode",mode]
        if reference: cmd+=["--reference",str(reference)]
        print("[speed suite]",label,flush=True)
        rc=stream([*cmd,"--",*args],folder/"run.log",a.repo)
        row=json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else {"status":"failed"}
        row.update(returncode=rc,directory=str(folder))
        if rc and not (rc==OOM_EXIT and row.get("status")=="cuda_oom"): row["status"]="failed"
        report["arms"][label]=row; save()
        return row
    try:
        baseline=attempt("int8-26","int8",None,26)
        if baseline.get("status")!="finished" or baseline.get("completed_updates")!=LIMIT:
            raise RuntimeError("native baseline failed")
        reference=out/"int8-26"/"combined-trace.json"
        trace=json.loads(reference.read_text(encoding="utf-8"))
        tokens=sorted({int(row["tokens"]) for row in trace["steps"]})
        if not tokens or any(t<=0 or t%256 for t in tokens): raise ValueError("invalid actual token inventory")
        common=max(tokens,key=lambda t:sum(row["tokens"]==t for row in trace["steps"]))
        chosen=sorted({common,max(tokens)})
        report["observed_tokens"]=tokens; report["screen_tokens"]=chosen; save()
        screen=out/"packed-speed-gate.json"
        rc=stream([sys.executable,"-u",str(Path(__file__).with_name("speed_gate.py")),"--raw",str(raw),
                   "--prepared",str(a.prepared),"--execution",str(a.execution),"--out",str(screen),"--tokens",*map(str,chosen)],
                  out/"packed-speed-gate.log",a.repo)
        gate=json.loads(screen.read_text(encoding="utf-8")) if screen.is_file() else {}
        report["screen"]=gate; save()
        if rc==3 and gate.get("status")=="no_qualifying_candidate":
            report["status"]="no_qualifying_candidate"; return 0
        if rc or gate.get("status")!="completed" or not gate.get("winners"):
            raise RuntimeError("packed speed screen failed or backend unavailable")
        median=baseline["median_step_seconds"]
        for name,winner in gate["winners"].items():
            base=ex.NAME if name=="q4-had" else name
            mode=winner["mode"]
            label=f"{name}-{mode}-26"
            row=attempt(label,base,mode,26)
            if qualified(row,median): report["qualified"].append(label)
            if (row.get("status")=="finished" and row.get("minimum_step_end_free_bytes",0)>=MIN_FREE
                and row.get("median_step_seconds",float("inf"))<=1.25*median):
                label=f"{name}-{mode}-22"
                row=attempt(label,base,mode,22)
                if qualified(row,median): report["qualified"].append(label)
            save()
        if any(label.endswith("-22") for label in report["qualified"]):
            attempt("int8-22","int8",None,22)
        report["status"]="completed" if report["qualified"] else "no_qualifying_candidate"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc)); raise
    finally:
        save()
        sys.path.insert(0,str(a.repo/"src"))
        from fizgig.training import holdout
        try: holdout.give_back(str(hold))
        finally:
            bundle=out/"compression-suite-results.zip"
            with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".log",".toml"):
                        z.write(p,str(p.relative_to(out)))
            print("Results bundle:",bundle,flush=True)
    return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("repo","prepared","execution","out"): ap.add_argument("--"+k,type=Path,required=True)
    argv=sys.argv[1:]; cut=argv.index("--")
    return run(ap.parse_args(argv[:cut]),argv[cut+1:])

if __name__=="__main__": sys.exit(main())
