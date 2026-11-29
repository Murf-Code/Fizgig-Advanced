"""Run independent Q4 research tests sequentially in fresh processes."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[3]
SCRIPTS=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--out-root",type=Path,default=ROOT/"output_loras")
    a=ap.parse_args()
    raw,archive=a.raw.resolve(),a.archive.resolve()
    for p in (raw,archive):
        if not p.is_file(): ap.error("missing file: "+str(p))
    out=a.out_root.resolve()/("q4-validation-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"running","raw":str(raw),"archive":str(archive),"stages":[]}
    try:
        report["revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        report["revision"]=None
    def save():
        tmp=out/"suite-report.tmp"
        tmp.write_text(json.dumps(report,indent=2),encoding="utf-8")
        tmp.replace(out/"suite-report.json")
    stages=[
        ("fast-equivalence","cuda_equivalence.py",["--repo",str(ROOT),"--codec","q4-had","--fast-q4"]),
        ("full-shape","q4_fast_bench.py",["--raw",str(raw),"--archive",str(archive)])
    ]
    print("Reports:",out,flush=True)
    try:
        for i,(name,script,flags) in enumerate(stages,1):
            result=out/(name+".json")
            cmd=[sys.executable,"-u",str(SCRIPTS/script),*flags,"--out",str(result)]
            rec={"stage":name,"status":"running","command":cmd}
            report["stages"].append(rec)
            save()
            print(f"\n=== Stage {i}/{len(stages)}: {name} ===",flush=True)
            start=time.monotonic()
            with (out/(name+".log")).open("w",encoding="utf-8") as log:
                try:
                    with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          text=True,encoding="utf-8",errors="replace",bufsize=1) as proc:
                        for line in proc.stdout:
                            log.write(line); log.flush()
                            print(line,end="",flush=True)
                        rc=proc.wait()
                    rec.update(returncode=rc,status="passed" if rc==0 and result.is_file() else "failed")
                    if result.is_file():
                        rec["report_status"]=json.loads(result.read_text(encoding="utf-8")).get("status")
                        if rec["report_status"] not in ("passed","completed"):
                            rec["status"]="failed"
                except (OSError,ValueError) as e:
                    rec.update(status="error",error=str(e))
            rec["seconds"]=time.monotonic()-start
            save()
        report["status"]="completed" if all(r["status"]=="passed" for r in report["stages"]) else "completed_with_failures"
    except KeyboardInterrupt:
        report["status"]="interrupted"
        raise
    finally:
        save()
        bundle=out/"q4-validation-results.zip"
        with zipfile.ZipFile(bundle,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file() and p.suffix in (".json",".log"):
                    z.write(p,p.name)
        print("\nSend this results bundle:",bundle,flush=True)
    return int(report["status"]!="completed")

if __name__=="__main__":
    sys.exit(main())
