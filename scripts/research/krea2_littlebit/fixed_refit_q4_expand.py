"""Phase 9: resumable development-only Q4 expansion.

Capture missing projections with the frozen raw teacher on the original fit
and selection splits. Keep the 12 qualified payloads byte-for-byte. Never
read the independent confirmation tensors for fitting. Publish only a
research candidate and a provenance lock; no training dispatch changes.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import torch
from filelock import FileLock
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import fixed_refit_bank as bank
import fixed_format_refit as refit
import fixed_refit_screen as screen
import fixed_refit_q4_runtime as prior
import native_codec as nc
from fit_queue import atomic_json

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"output_loras/littlebit_comparisons"
RUNTIME_SHA="db0353f9c5f6db84395a3044f510b3303394628441521e0e14ba34ffc76ab3cb"
PROTOCOL="q4-expanded-development-v1"
POLICY="per-projection: positive J and component gate vs control; code also >=1% incremental J vs scale"
MAXITER=30

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def missing_keys():
    return tuple(sorted(nc.ELIGIBLE-set(refit.KEYS)))

def derive_plan(dev,keys):
    if dev.get("confirmation_lock_sha256") is not None or not keys or set(keys)&set(refit.KEYS):
        raise ValueError("expected original development plan and unqualified projections")
    p={**dev,"keys":list(keys),"expansion_parent_plan_sha256":dev["plan_sha256"]}
    p.pop("plan_sha256")
    p["plan_sha256"]=bank.digest(p)
    return p

def ensure_json(path,value):
    if path.exists():
        if read(path)!=value: raise ValueError("resume identity mismatch: "+str(path))
    else: atomic_json(path,value)

def check_file(p,expected):
    if bank.sha(p)!=expected: raise ValueError("pinned file changed: "+str(p))

def runtime_report(a):
    if a.runtime_report is not None:
        check_file(a.runtime_report,RUNTIME_SHA)
        return a.runtime_report
    matches=[p for p in sorted(BASE.glob("q4-runtime-*/runtime-report.json")) if bank.sha(p)==RUNTIME_SHA]
    if not matches: raise ValueError("qualified Phase 8 runtime-report.json not found; supply --runtime-report")
    return matches[0]

def inputs(a):
    lp=a.development/"code-refinement"/"selection-lock.json"
    dp=a.development/"capture-plan.json"
    check_file(lp,prior.LOCK_SHA); check_file(dp,prior.DEV_SHA)
    rp=runtime_report(a); rr=read(rp)
    if (rr.get("status")!="completed" or rr.get("qualified") is not True
        or rr.get("lock_sha256")!=prior.LOCK_SHA
        or rr.get("confirmation_sha256")!=prior.CONFIRM_SHA):
        raise ValueError("qualified runtime result required")
    lock=read(lp); dev=bank.load_plan(dp)
    hashes=lock["controls"]
    if (lock["plan_sha256"]!=dev["plan_sha256"] or hashes["raw"]!=dev["raw_sha256"]
        or lock["formats"]["q4"]["chosen"]!="scale_code"
        or set(lock["formats"]["q4"]["payloads"])!=set(refit.KEYS)):
        raise ValueError("invalid qualified payload inventory")
    check_file(a.raw,hashes["raw"]); check_file(a.q4,hashes["q4"])
    preserved=lock["formats"]["q4"]["payloads"]
    for v in preserved.values():
        p=lp.parent/v["file"]
        if p.resolve().parent!=lp.parent.resolve(): raise ValueError("unsafe payload path")
        check_file(p,v["sha256"])
    # Bind every fit/selection input, but never open the old confirmation
    # cache or any fresh confirmation tensor.
    chosen=set(dev["splits"]["fit"]+dev["splits"]["selection"])
    for row in dev["items"]:
        if row["cluster"] in chosen:
            for k in ("source","latent","text","caption"):
                if k in row: check_file(Path(row[k]),row[k+"_sha256"])
    return dev,hashes,preserved,lp.parent

def next_attempt(parent):
    parent.mkdir(parents=True,exist_ok=True)
    i=0
    while True:
        p=parent/f"attempt-{i:04d}"
        try: p.mkdir(); return p
        except FileExistsError: i+=1

def disk_guard(path,need):
    if shutil.disk_usage(path).free<need+1024**3:
        raise OSError(f"insufficient free disk: need {need/2**30:.2f} GiB plus 1 GiB reserve")

def capture_stage(a,plan,split,estimated_bytes):
    if split not in ("fit","selection"): raise ValueError("development capture only")
    parent=a.out/("capture-"+split)
    marker=a.out/(split+"-bank.json")
    if marker.exists():
        v=read(marker); folder=a.out/v["folder"]
        if folder.resolve().parent.parent!=parent.resolve(): raise ValueError("unsafe bank path")
        check_file(folder/"bank.json",v["sha256"])
        return folder,screen.read_bank(folder,plan,split)
    disk_guard(a.out,estimated_bytes)
    attempt=next_attempt(parent); folder=attempt/"bank"
    # Isolated subprocess returns raw model RAM and CUDA allocations before CPU fitting.
    command=[sys.executable,"-u",str(Path(__file__).resolve()),"--capture-worker",split,
             "--raw",str(a.raw),"--q4",str(a.q4),"--development",str(a.development),
             "--out",str(a.out),"--runtime-report",str(runtime_report(a)),
             "--capture-out",str(folder)]
    with (attempt/"capture.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",bufsize=1)
        try:
            for line in proc.stdout:
                print(line,end="",flush=True); log.write(line); log.flush()
            if proc.wait()!=0: raise RuntimeError("teacher capture failed; see "+str(attempt))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    result=screen.read_bank(folder,plan,split)
    atomic_json(marker,{"folder":str(folder.relative_to(a.out)),"sha256":bank.sha(folder/"bank.json")})
    return folder,result

def choose(key,metrics):
    scale=screen.compare([metrics["control"]],[metrics["scale_only"]],keys=[key])
    code=screen.compare([metrics["control"]],[metrics["scale_code"]],keys=[key])
    inc=screen.compare([metrics["scale_only"]],[metrics["scale_code"]],keys=[key])
    winner="control"
    if scale["relative_gain"]>0 and scale["component_gate"]: winner="scale_only"
    if code["relative_gain"]>0 and code["component_gate"] and inc["relative_gain"]>=.01:
        winner="scale_code"
    return winner,{"scale_only":scale,"scale_code":code,"increment_over_scale":inc}

def validate_record(row,key,identity,original,spec,folder):
    if row["key"]!=key or row["identity"]!=identity:
        raise ValueError("projection checkpoint identity mismatch")
    winner,comparisons=choose(key,row["metrics"])
    if row["chosen"]!=winner or row["comparisons"]!=comparisons:
        raise ValueError("projection checkpoint decision mismatch")
    if winner=="control":
        if row.get("artifact") is not None: raise ValueError("unexpected control artifact")
        return original
    v=row["artifact"]
    p=folder/v["file"]
    if p.resolve().parent.parent!=folder.resolve(): raise ValueError("unsafe checkpoint payload path")
    return prior.payload(original,spec,{**v,"file":p.name},p.parent)

def fit_one(a,key,identity,raw,arch,spec,fit_dir,fit,sel_dir,sel,plan):
    folder=a.out/"projections"/key
    folder.mkdir(parents=True,exist_ok=True)
    record=folder/"result.json"
    original=arch.get_tensor(key)
    if record.exists():
        row=read(record)
        validate_record(row,key,identity,original,spec,folder)
        return row
    start=time.monotonic()
    m,n=spec["shape"]
    estimate=screen.check_workspace(m,n,len(fit["records"])*16,a.workspace_gib*2**30)
    z=screen.teacher(raw,key,spec)
    q,s,high=refit.unpack_payload(original,spec)
    x,g=refit.normalized_panels(z,screen.panels(fit_dir,fit,key,z))
    arms,diag=refit.fit_projection(z,x,g,q,s,high,maxiter=MAXITER,code_sweep=True)
    del x,g
    pan=screen.panels(sel_dir,sel,key,z)
    metrics={name:screen.stats(z,refit.decode(codes,scales,high),pan,plan["splits"]["selection"])
             for name,(codes,scales,_) in arms.items()}
    winner,comparisons=choose(key,metrics)
    artifact=None
    if winner!="control":
        codes,scales,_=arms[winner]
        packed=refit.pack_payload(original,spec,codes,scales,high)
        attempt=next_attempt(folder)
        path=attempt/"payload.safetensors"
        save_file({"payload":packed},str(path))
        artifact={"file":str(path.relative_to(folder)),"sha256":bank.sha(path),"bytes":packed.nbytes}
    row={"key":key,"identity":identity,"chosen":winner,"comparisons":comparisons,"metrics":metrics,
         "fit":{k:v[2] for k,v in arms.items()},"diagnostics":diag,"artifact":artifact,
         "workspace_estimate_bytes":estimate,"seconds":time.monotonic()-start,
         "process_peak_rss_bytes":screen.peak_process_rss()}
    validate_record(row,key,identity,original,spec,folder)
    atomic_json(record,row)
    return row

def assemble(a,hashes,preserved,preserved_folder,rows,identity,plan,lock_path):
    """Same tensor inventory and payload bytes, separate research provenance."""
    existing=lock_path.exists()
    if existing:
        locked=read(lock_path)
        if locked["identity"]!=identity or locked["promotion_allowed"] is not False:
            raise ValueError("expanded archive lock identity mismatch")
    else:
        locked=None
    with safe_open(str(a.q4),framework="pt",device="cpu") as f:
        specs=screen.check_archive(f,hashes["raw"],"q4")
        if set(rows)|set(preserved)!=set(specs) or set(rows)&set(preserved):
            raise ValueError("incomplete expanded projection inventory")
        if locked is None: disk_guard(a.out,sum(f.get_tensor(k).nbytes for k in specs))
        values={}; inventory={}
        for key in sorted(specs):
            original=f.get_tensor(key)
            if key in preserved:
                p=prior.payload(original,specs[key],preserved[key],preserved_folder)
                chosen="preserved_scale_code"
            else:
                row=rows[key]
                p=validate_record(row,key,identity,original,specs[key],a.out/"projections"/key)
                chosen=row["chosen"]
            values[key]=p
            inventory[key]={"chosen":chosen,"bytes":p.nbytes,
                            "payload_sha256":__import__("hashlib").sha256(p.numpy().tobytes()).hexdigest()}
        meta={**f.metadata(),"refinement_parent_archive_sha256":hashes["q4"],
              "refinement_identity":identity,"refinement_scope":PROTOCOL}
    if locked is None:
        attempt=next_attempt(a.out/"archive")
        dest=attempt/"q4-refined-research.safetensors"
        save_file(values,str(dest),metadata=meta)
    else:
        dest=a.out/locked["archive"]
        if dest.resolve().parent.parent!=(a.out/"archive").resolve(): raise ValueError("unsafe archive path")
        check_file(dest,locked["archive_sha256"])
    with safe_open(str(dest),framework="pt",device="cpu") as f:
        if set(f.keys())!=set(values) or nc.manifest(f)!=specs or f.metadata()!=meta:
            raise ValueError("expanded archive schema changed")
        for key,p in values.items():
            if not torch.equal(f.get_tensor(key),p): raise ValueError("expanded archive payload mismatch: "+key)
    check_file(a.q4,hashes["q4"]); check_file(a.raw,hashes["raw"])
    report={"status":"locked","protocol":PROTOCOL,"identity":identity,"controls":hashes,
            "development_plan_sha256":plan["plan_sha256"],"parent_lock_sha256":prior.LOCK_SHA,
            "runtime_report_sha256":RUNTIME_SHA,"archive":str(dest.relative_to(a.out)),
            "archive_sha256":bank.sha(dest),"file_bytes":dest.stat().st_size,
            "payload_bytes":sum(v["bytes"] for v in inventory.values()),"inventory":inventory,
            "promotion_allowed":False,"scope":"research only; new independent full-inventory qualification required"}
    ensure_json(lock_path,report)
    return report

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(a.out/"run.lock"),timeout=0):
        start=time.monotonic()
        report={"status":"running","protocol":PROTOCOL,"promotion_allowed":False,"completed":0}
        try:
            dev,hashes,preserved,preserved_folder=inputs(a)
            keys=missing_keys()
            plan=derive_plan(dev,keys)
            ensure_json(a.out/"capture-plan.json",plan)
            # Bind the executable recipe to resume checkpoints, including
            # solver implementations; doc-only Git changes do not affect it.
            names=("fixed_refit_q4_expand.py","fixed_refit_bank.py","fixed_refit_screen.py",
                   "fixed_format_refit.py","hadamard_scale_core.py","hadamard_combined_core.py",
                   "native_codec.py","geometry_codec.py","q4_execution.py","fixed_refit_q4_runtime.py")
            recipe={"protocol":PROTOCOL,"plan_sha256":plan["plan_sha256"],"controls":hashes,
                    "policy":POLICY,"maxiter":MAXITER,"threads":a.threads,"torch":str(torch.__version__),
                    "parent_lock_sha256":prior.LOCK_SHA,"runtime_report_sha256":RUNTIME_SHA,
                    "sources":{n:bank.sha(Path(__file__).with_name(n)) for n in names}}
            ensure_json(a.out/"recipe.json",recipe)
            with safe_open(str(a.q4),framework="pt",device="cpu") as arch:
                specs=screen.check_archive(arch,hashes["raw"],"q4")
                # 16 BF16 rows for both input and output + conservative header overhead.
                per_capture=sum(32*sum(specs[k]["shape"])+1024 for k in keys)
                fit_bytes=per_capture*len(plan["splits"]["fit"])*4
                sel_bytes=per_capture*len(plan["splits"]["selection"])*4
                payload_bytes=sum(arch.get_tensor(k).nbytes for k in specs)
            report.update(remaining_projections=len(keys),preserved_projections=len(preserved),
                          estimated_bank_bytes=fit_bytes+sel_bytes,payload_bytes=payload_bytes)
            atomic_json(a.out/"expansion-report.json",report)
            # Guard remaining disk use; include candidate checkpoint payloads and
            # final archive. Existing completed checkpoints count toward free disk.
            missing_bank=(0 if (a.out/"fit-bank.json").exists() else fit_bytes)+(0 if (a.out/"selection-bank.json").exists() else sel_bytes)
            if not (a.out/"expanded-lock.json").exists():
                disk_guard(a.out,missing_bank+2*payload_bytes)
            fit_dir,fit=capture_stage(a,plan,"fit",fit_bytes)
            sel_dir,sel=capture_stage(a,plan,"selection",sel_bytes)
            identity=bank.digest({"recipe":recipe,"fit_bank":bank.sha(fit_dir/"bank.json"),
                                  "selection_bank":bank.sha(sel_dir/"bank.json")})
            rows={}
            with safe_open(str(a.raw),framework="pt",device="cpu") as raw,safe_open(str(a.q4),framework="pt",device="cpu") as arch:
                for i,key in enumerate(keys,1):
                    print(f"[Q4 expansion] {i}/{len(keys)} {key}",flush=True)
                    rows[key]=fit_one(a,key,identity,raw,arch,specs[key],fit_dir,fit,sel_dir,sel,plan)
                    report["completed"]=i
                    report["choices"]={v:sum(x["chosen"]==v for x in rows.values()) for v in screen.ARMS}
                    atomic_json(a.out/"expansion-report.json",report)
                    gc.collect()
            # Verify saved banks again before publishing the research candidate.
            screen.read_bank(fit_dir,plan,"fit"); screen.read_bank(sel_dir,plan,"selection")
            if identity!=bank.digest({"recipe":recipe,"fit_bank":bank.sha(fit_dir/"bank.json"),
                                      "selection_bank":bank.sha(sel_dir/"bank.json")}):
                raise ValueError("development bank changed")
            inputs(a)
            report["new_projection_selection"]=screen.compare(
                [rows[k]["metrics"]["control"] for k in keys],
                [rows[k]["metrics"][rows[k]["chosen"]] for k in keys],keys=keys)
            locked=assemble(a,hashes,preserved,preserved_folder,rows,identity,plan,a.out/"expanded-lock.json")
            report.update(status="completed",expanded_lock_sha256=bank.sha(a.out/"expanded-lock.json"),
                          archive=locked["archive"],archive_sha256=locked["archive_sha256"],
                          archive_file_bytes=locked["file_bytes"])
        except BaseException as exc:
            report.update(status="error",error=str(exc))
            raise
        finally:
            report["invocation_seconds"]=time.monotonic()-start
            atomic_json(a.out/"expansion-report.json",report)
            tmp=a.out/"expansion-results.tmp"
            with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
                for p in sorted(a.out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".log"):
                        z.write(p,str(p.relative_to(a.out)))
            os.replace(tmp,a.out/"expansion-results.zip")
            print("Results:",a.out/"expansion-results.zip",flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--q4",type=Path,default=ROOT/"output_loras/q4-execution-v2/q4-execution.safetensors")
    p.add_argument("--development",type=Path,default=BASE/"littlebit-20261201-061313-4692c3/compression-accuracy")
    p.add_argument("--runtime-report",type=Path)
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--workspace-gib",type=float,default=32)
    p.add_argument("--capture-worker",choices=("fit","selection"),help=argparse.SUPPRESS)
    p.add_argument("--capture-out",type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    for k in ("raw","q4","development","out","runtime_report","capture_out"):
        if getattr(a,k) is not None: setattr(a,k,getattr(a,k).resolve())
    if a.threads<1 or not math.isfinite(a.workspace_gib) or a.workspace_gib<=0:
        p.error("positive resource limits required")
    torch.set_num_threads(a.threads)
    if a.capture_worker:
        dev,*_=inputs(a)
        keys=missing_keys()
        if a.capture_out is None or read(a.out/"capture-plan.json")!=derive_plan(dev,keys):
            raise ValueError("invalid expansion capture binding")
        bank.capture(ROOT,a.raw,a.out/"capture-plan.json",a.capture_worker,a.capture_out,swaps=26,keys=keys)
    else: run(a)

if __name__=="__main__": main()
