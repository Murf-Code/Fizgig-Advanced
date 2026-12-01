"""One research queue: verified saved archives, fresh teacher bank, locked refit.

Runs capture and CPU fitting in separate processes to release model/GPU RAM.
Only JSON/logs are bundled; never publish or overwrite a full compressed base.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import tomllib
import zipfile
from fit_queue import atomic_json
from fixed_refit_bank import sha,freeze_plan
from q4_execution import NAME as Q4_PROTOCOL

PROTOCOL="compression-accuracy-v1"

def stream(cmd,log,repo,timeout=None):
    with log.open("w",encoding="utf-8") as f:
        with subprocess.Popen(cmd,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",bufsize=1) as proc:
            expired=threading.Event()
            def expire():
                if proc.poll() is None:
                    expired.set(); proc.kill()
            timer=threading.Timer(timeout,expire) if timeout is not None else None
            if timer: timer.start()
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True); f.write(line); f.flush()
                rc=proc.wait()
                if expired.is_set(): raise TimeoutError('bounded pilot stage timed out')
                return rc
            except BaseException:
                if proc.poll() is None: proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise
            finally:
                if timer: timer.cancel()

def archived_controls(a):
    prep=json.loads(a.prepared.read_text(encoding="utf-8"))
    ex=json.loads(a.execution.read_text(encoding="utf-8"))
    raw_hash=sha(a.raw)
    q4=a.execution.parent/"q4-execution.safetensors"
    hybrid=a.prepared.parent/"qh-overlay3.safetensors"
    if (prep.get("status")!="completed" or prep.get("protocol")!="compression-closeout-v1"
        or ex.get("status")!="completed" or ex.get("protocol")!=Q4_PROTOCOL
        or prep["raw_sha256"]!=raw_hash or ex["raw_sha256"]!=raw_hash
        or ex["source_sha256"]!=prep["q4"]["sha256"]
        or sha(q4)!=ex["archive_sha256"] or sha(hybrid)!=prep["hybrid"]["sha256"]
        or q4.stat().st_size!=ex["file_bytes"] or hybrid.stat().st_size!=prep["hybrid"]["file_bytes"]):
        raise ValueError("Saved archive identity mismatch; do not repack or overwrite controls.")
    return {"raw":raw_hash,"q4":ex["archive_sha256"],"hybrid":prep["hybrid"]["sha256"]},q4,hybrid

def manifest(a):
    sys.path.insert(0,str(a.repo.resolve()/"src"))
    from fizgig.families.registry import get
    from fizgig.families.cache_preflight import scan,_header
    from fizgig.web.fixed_refit_plan import validate_snapshot
    data=json.loads(a.snapshot.read_text(encoding="utf-8"))
    if data.get("source_clusters_reviewed") is not True:
        raise ValueError("Source review required.")
    text=a.dataset.read_text(encoding="utf-8"); cfg=tomllib.loads(text)
    general=cfg["general"]; sets=cfg["datasets"]
    if general.get("holdout_file") or len(sets)!=1:
        raise ValueError("Accuracy bank requires a single unheld image folder.")
    ds=sets[0]; folder=Path(ds["image_directory"]); cache=Path(ds["cache_directory"])
    rows=data["sources"]
    validate_snapshot(folder,rows,16 if getattr(a,"confirm_parent",None) else 32)
    result=scan(get("krea2"),text,vae_model=str(a.vae),text_model=str(a.te))
    if result is None or result["latents"] or result["text"]:
        raise ValueError("Native cache provenance not verified after cache stages.")
    out=[]
    for row in rows:
        source=Path(row["source"])
        w,h,_=_header(source)
        latent=cache/f"{source.stem}_{w:04d}x{h:04d}_krea2drv.safetensors"
        te=cache/f"{source.stem}_krea2drv_te.safetensors"
        out.append({"cluster":row["source_sha256"],"source":str(source.resolve()),
                    "latent":str(latent.resolve()),"text":str(te.resolve()),
                    "source_sha256":row["source_sha256"],"caption":str(source.with_suffix(".txt")),
                    "caption_sha256":row["caption_sha256"]})
    target=a.out/"capture-manifest.json"
    atomic_json(target,{"source_clusters_reviewed":True,"items":out})
    return target

def bundle(out):
    target=out/"accuracy-suite-results.zip"
    tmp=out/"accuracy-suite-results.tmp"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in (".json",".log",".toml"):
                z.write(p,str(p.relative_to(out)))
    os.replace(tmp,target)

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    report_path=a.out/"accuracy-suite-report.json"
    if report_path.exists(): raise FileExistsError(report_path)
    report={"status":"running","protocol":PROTOCOL,"stages":{},"promotion_allowed":False}
    started=time.monotonic()
    def save():
        report["seconds"]=time.monotonic()-started
        atomic_json(report_path,report)
    def stage(label,script,*args,timeout=None):
        stage_start=time.monotonic()
        report["stages"][label]={"status":"running"}; save()
        print("[accuracy suite]",label,flush=True)
        try:
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name(script)),*map(str,args)],
                      a.out/(label+".log"),a.repo,timeout=timeout)
        except BaseException as exc:
            report["stages"][label]={"status":"failed","error":str(exc),"seconds":time.monotonic()-stage_start}; save(); raise
        report["stages"][label]={"status":"finished" if rc==0 else "failed","returncode":rc,"seconds":time.monotonic()-stage_start}
        save()
        if rc: raise RuntimeError(label+" failed; see its log.")
    save()
    try:
        hashes,q4,hybrid=archived_controls(a)
        report["controls"]=hashes
        report["revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.repo,text=True).strip()
        m=manifest(a); plan=a.out/"capture-plan.json"
        parent=getattr(a,"confirm_parent",None)
        if parent is None:
            freeze_plan(m,a.raw,plan)
        else:
            if a.full or getattr(a,"selection_only",False):
                raise ValueError("conflicting confirmation modes")
            from fixed_refit_bank import load_plan
            from fixed_refit_screen import verify_fresh_binding,verify_locked_files
            lock=parent/"code-refinement"/"selection-lock.json"
            dev=parent/"capture-plan.json"
            if sha(lock)!=a.confirm_lock_sha or sha(dev)!=a.development_plan_sha:
                raise ValueError("pinned development plan or lock changed")
            old=json.loads(lock.read_text(encoding="utf-8"))
            fresh=freeze_plan(m,a.raw,plan,confirmation_lock=a.confirm_lock_sha)
            verify_fresh_binding(fresh,load_plan(dev),old,a.confirm_lock_sha,hashes)
            verify_locked_files(lock,old)
            with (lock.parent/"fresh-confirmation-started.json").open("x",encoding="utf-8") as f:
                json.dump({"lock_sha256":a.confirm_lock_sha,"plan_sha256":sha(plan),
                           "output":str(a.out.resolve())},f)
            report.update(selection_lock_sha256=a.confirm_lock_sha,confirmation_reserved=True)
        report["plan_sha256"]=sha(plan)
        common=["--raw",a.raw,"--plan",plan]
        def capture(split):
            stage("capture-"+split,"fixed_refit_bank.py","capture","--repo",a.repo,*common,
                  "--split",split,"--out",a.out/split,"--swaps",26)
        controls=[*common,"--q4",q4,"--q4-sha",hashes["q4"],"--hybrid",hybrid,"--hybrid-sha",hashes["hybrid"]]
        if parent is not None:
            capture("confirmation")
            result=a.out/"confirmation.json"
            stage("confirm","fixed_refit_screen.py","confirm",*controls,"--lock",lock,
                  "--lock-sha",a.confirm_lock_sha,"--development-plan",dev,
                  "--confirmation",a.out/"confirmation","--out",result)
            confirmed=json.loads(result.read_text(encoding="utf-8"))
            if (confirmed.get("status")!="completed" or confirmed.get("lock_sha256")!=a.confirm_lock_sha
                or confirmed.get("fresh_source_qualification") is not True
                or confirmed.get("confirmation_plan_sha256")!=sha(plan)
                or confirmed.get("promotion_allowed") is not False):
                raise ValueError("incomplete fresh confirmation evidence")
            if archived_controls(a)[0]!=hashes: raise ValueError("immutable controls changed")
            report.update(status="completed",outcome="fresh_confirmation_complete",confirmation=confirmed)
            return
        selection_only=getattr(a,"selection_only",False)
        if a.full and selection_only: raise ValueError("conflicting accuracy stages")
        if not a.full and not selection_only:
            stage("capture-pilot","fixed_refit_bank.py","capture","--repo",a.repo,*common,
                  "--split","fit","--out",a.out/"pilot-bank","--swaps",26,"--pilot",timeout=900)
            pilot=a.out/"pilot.json"
            stage("fit-pilot","fixed_refit_pilot.py",*controls,"--bank",a.out/"pilot-bank","--out",pilot,timeout=1200)
            result=json.loads(pilot.read_text(encoding="utf-8"))
            if (result.get("status")!="completed" or result.get("protocol")!="fixed-refit-pilot-v1"
                or result.get("controls")!=hashes or result.get("promotion_allowed") is not False
                or set(result.get("formats",{}))!={"q4","hybrid"}):
                raise ValueError("incomplete pilot evidence")
            if archived_controls(a)[0]!=hashes: raise ValueError("immutable controls changed")
            report.update(status="completed",outcome="pilot_complete",pilot=result)
            return
        capture("fit"); capture("selection")
        selected=a.out/"selected"
        stage("select","fixed_refit_screen.py","select",*controls,
              "--fit",a.out/"fit","--selection",a.out/"selection","--out",selected,
              *([] if selection_only else ["--code-sweep"]))
        lock=selected/"selection-lock.json"
        lock_sha=sha(lock)
        selected_data=json.loads(lock.read_text(encoding="utf-8"))
        choices={k:v["chosen"] for k,v in selected_data["formats"].items()}
        report.update(selection_lock_sha256=lock_sha,choices=choices); save()
        if set(choices)!={"q4","hybrid"} or any(v not in ("control","scale_only","scale_code") for v in choices.values()):
            raise ValueError("invalid selection evidence")
        if selection_only:
            if selected_data.get("code_sweep") is not False or any(v not in ("control","scale_only") for v in choices.values()):
                raise ValueError("selection-only stage must not change codes")
            if archived_controls(a)[0]!=hashes: raise ValueError("immutable controls changed")
            report.update(status="completed",outcome="scale_selection_complete",
                          selection={k:v["selection"] for k,v in selected_data["formats"].items()},
                          confirmation_sealed=True,provisional_selection=True)
            return
        if all(v=="control" for v in choices.values()):
            report["outcome"]="retain_controls_no_selection_gain"
        else:
            capture("confirmation")
            result=a.out/"confirmation.json"
            stage("confirm","fixed_refit_screen.py","confirm",*controls,"--lock",lock,
                  "--lock-sha",lock_sha,"--confirmation",a.out/"confirmation","--out",result)
            confirmed=json.loads(result.read_text(encoding="utf-8"))
            if (confirmed.get("status")!="completed" or confirmed.get("lock_sha256")!=lock_sha
                or confirmed.get("promotion_allowed") is not False):
                raise ValueError("incomplete confirmation evidence")
            report["outcome"]="numerical_screen_complete"
            report["confirmation"]=confirmed
        if archived_controls(a)[0]!=hashes: raise ValueError("immutable controls changed")
        report["status"]="completed"
    except BaseException as e:
        report.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "error",error=str(e))
        raise
    finally:
        save(); bundle(a.out)
        print("Results bundle:",a.out/"accuracy-suite-results.zip",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","raw","prepared","execution","dataset","snapshot","vae","te","out"):
        p.add_argument("--"+key,type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--selection-only",action="store_true",help="Fit scales and select on development data; never capture confirmation")
    mode.add_argument("--full",action="store_true",help="Explicit opt-in to complete numerical screen; default stops after pilot")
    mode.add_argument("--confirm-parent",type=Path,help="Fresh confirmation of locked code winners")
    p.add_argument("--confirm-lock-sha")
    p.add_argument("--development-plan-sha")
    a=p.parse_args()
    if a.confirm_parent and not (a.confirm_lock_sha and a.development_plan_sha):
        p.error("confirmation requires pinned lock and development plan hashes")
    run(a)

if __name__=="__main__": main()
