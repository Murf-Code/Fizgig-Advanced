"""One CPU-only legal-code sweep from a saved scale-selection run.

No teacher recapture, no confirmation access, no full archive publication.
The original run and scale candidates remain immutable.
"""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import time
import zipfile
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import fixed_format_refit as refit
import fixed_refit_screen as screen
from fixed_refit_bank import load_plan, sha
from fit_queue import atomic_json
from hadamard_combined_core import Fit


def load_parent(run, expected_lock_sha):
    report=json.loads((run/"accuracy-suite-report.json").read_text(encoding="utf-8"))
    lock_path=run/"selected"/"selection-lock.json"
    plan_path=run/"capture-plan.json"
    if (report.get("status")!="completed" or report.get("outcome")!="scale_selection_complete"
        or report.get("confirmation_sealed") is not True or report.get("promotion_allowed") is not False
        or report.get("selection_lock_sha256")!=expected_lock_sha
        or sha(lock_path)!=expected_lock_sha or sha(plan_path)!=report["plan_sha256"]):
        raise ValueError("parent scale-selection evidence mismatch")
    if (run/"confirmation").exists() or (run/"confirmation.json").exists():
        raise ValueError("parent confirmation no longer sealed")
    lock=json.loads(lock_path.read_text(encoding="utf-8"))
    plan=load_plan(plan_path)
    if (lock.get("status")!="locked" or lock.get("protocol")!="fixed-refit-lock-v1"
        or lock.get("code_sweep") is not False or lock["plan_sha256"]!=plan["plan_sha256"]
        or lock["controls"]!=report["controls"] or set(lock["formats"])!=set(screen.FORMATS)
        or any(v["chosen"]!="scale_only" for v in lock["formats"].values())
        or report.get("choices")!={k:"scale_only" for k in screen.FORMATS}
        or not isinstance(lock.get("maxiter"),int) or not 1<=lock["maxiter"]<=30):
        raise ValueError("expected both scale-only winners, bounded parent solver")
    for split in ("fit","selection"):
        if sha(run/split/"bank.json")!=lock[split+"_bank_sha256"]:
            raise ValueError("parent bank manifest changed")
    return report,lock,plan


def same_stats(actual,saved):
    # Recompute from the actual locked payload and captured panels rather
    # than accepting the parent's JSON scores as evidence by themselves.
    if not (np.isclose(actual["weight"],saved["weight"],rtol=1e-8,atol=1e-12)
        and np.allclose(actual["energy"],saved["energy"],rtol=1e-7,atol=1e-15)):
        raise ValueError("parent selection scores do not reproduce")


def locked_payload(folder,artifact,original,spec,q,high):
    path=folder/artifact["file"]
    if path.resolve().parent!=folder.resolve() or sha(path)!=artifact["sha256"]:
        raise ValueError("parent scale payload hash mismatch")
    data=load_file(str(path))
    if (set(data)!={"payload"} or data["payload"].nbytes!=original.nbytes
        or artifact["bytes"]!=original.nbytes):
        raise ValueError("parent scale payload size mismatch")
    cq,ss,ch=refit.unpack_payload(data["payload"],spec)
    if not torch.equal(cq,q) or not torch.equal(ch,high):
        raise ValueError("parent scale-only codes or mask changed")
    if not torch.equal(refit.pack_payload(original,spec,cq,ss,ch),data["payload"]):
        raise ValueError("parent scale payload roundtrip mismatch")
    return ss


def refine(a):
    run=a.run.resolve()
    report,parent,plan=load_parent(run,a.lock_sha)
    hashes=parent["controls"]
    controls=SimpleNamespace(raw=a.raw,q4=a.q4,hybrid=a.hybrid,
                             q4_sha=hashes["q4"],hybrid_sha=hashes["hybrid"])
    if screen.verify_controls(controls,plan)!=hashes:
        raise ValueError("wrong parent controls")
    fit=screen.read_bank(run/"fit",plan,"fit")
    selection=screen.read_bank(run/"selection",plan,"selection")
    a.out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    lock={**{k:parent[k] for k in ("status","protocol","plan_sha256","controls",
                    "fit_bank_sha256","selection_bank_sha256","maxiter")},
          "code_sweep":True,"parent_lock_sha256":a.lock_sha,"formats":{}}
    summary={"status":"running","protocol":"fixed-refit-code-continuation-v1",
             "parent_lock_sha256":a.lock_sha,"controls":hashes,
             "confirmation_sealed":True,"promotion_allowed":False,"formats":{}}
    try:
        for kind in screen.FORMATS:
            metrics={arm:[] for arm in screen.ARMS}
            files={"scale_only":{},"scale_code":{}}
            old=parent["formats"][kind]
            if set(old["payloads"])!=set(refit.KEYS):
                raise ValueError("incomplete parent scale inventory")
            with safe_open(str(a.raw),framework="pt",device="cpu") as raw, safe_open(str(getattr(a,kind)),framework="pt",device="cpu") as arch:
                specs=screen.check_archive(arch,hashes["raw"],kind)
                for i,key in enumerate(refit.KEYS):
                    start=time.monotonic()
                    print(f"[code {kind}] starting {i+1}/{len(refit.KEYS)} {key}",flush=True)
                    spec=specs[key]; m,n=spec["shape"]
                    budget=screen.check_workspace(m,n,len(fit["records"])*16,a.workspace_gib*2**30)
                    z=screen.teacher(raw,key,spec); original=arch.get_tensor(key)
                    q,s,high=refit.unpack_payload(original,spec)
                    ss=locked_payload(run/"selected",old["payloads"][key],original,spec,q,high)
                    fx=screen.panels(run/"fit",fit,key,z)
                    x,g=refit.normalized_panels(z,fx); del fx
                    f=Fit(z,x,g,refit.WEIGHTS,device=z.device,dtype=z.dtype)
                    before=refit.score(f,q,ss,high)
                    qq,di=refit.sweep(f,q,ss,high)
                    sf,si=refit.refit_scales(f,qq,ss,high,parent["maxiter"])
                    if si["after"]["objective"]>before["objective"]:
                        qq,sf=q.clone(),ss.clone()
                    after=refit.score(f,qq,sf,high)
                    del f,x,g
                    sx=screen.panels(run/"selection",selection,key,z)
                    for arm,codes,scales in (("control",q,s),("scale_only",q,ss),("scale_code",qq,sf)):
                        st=screen.stats(z,refit.decode(codes,scales,high),sx,plan["splits"]["selection"])
                        if arm!="scale_code":
                            same_stats(st,old["selection_energies"][arm][i])
                        metrics[arm].append(st)
                        if arm!="control":
                            payload=refit.pack_payload(original,spec,codes,scales,high)
                            name=f"{kind}-{arm}-{i:02d}.safetensors"
                            path=a.out/name; save_file({"payload":payload},str(path))
                            files[arm][key]={"file":name,"sha256":sha(path),"bytes":payload.nbytes}
                            del payload
                    atomic_json(a.out/f"{kind}-{i:02d}-code.json",
                        {"key":key,"fit_before":before,"fit_after":after,"sweep":di,"refit":si,
                         "seconds":time.monotonic()-start,"workspace_estimate_bytes":budget,
                         "process_peak_rss_bytes":screen.peak_process_rss()})
                    print(f"[code {kind}] {i+1}/{len(refit.KEYS)} {key}",flush=True)
                    del z,original,q,s,high,ss,qq,sf,sx,codes,scales
                    gc.collect()
            scale=screen.compare(metrics["control"],metrics["scale_only"])
            code=screen.compare(metrics["control"],metrics["scale_code"])
            inc=screen.compare(metrics["scale_only"],metrics["scale_code"])
            if not (scale["component_gate"] and scale["relative_gain"]>0):
                raise ValueError("parent scale winner failed reproduction")
            chosen="scale_code" if code["component_gate"] and code["relative_gain"]>0 and inc["relative_gain"]>=.01 else "scale_only"
            comparisons={"scale_only":scale,"scale_code":code,"increment_over_scale":inc}
            lock["formats"][kind]={"chosen":chosen,"selection":comparisons,
                                  "payloads":files[chosen],"selection_energies":metrics}
            summary["formats"][kind]={"chosen":chosen,"selection":comparisons}
            atomic_json(a.out/"code-report.json",summary)
        if screen.verify_controls(controls,plan)!=hashes:
            raise ValueError("controls changed")
        load_parent(run,a.lock_sha)
        lock["scope"]="development selection only; fresh independent confirmation required"
        lock["process_peak_rss_bytes"]=screen.peak_process_rss()
        atomic_json(a.out/"selection-lock.json",lock)
        summary.update(status="completed",selection_lock_sha256=sha(a.out/"selection-lock.json"))
    except BaseException as e:
        summary.update(status="error",error=str(e))
        raise
    finally:
        summary["seconds"]=time.monotonic()-started
        atomic_json(a.out/"code-report.json",summary)
        with zipfile.ZipFile(a.out/"code-results.zip","w",zipfile.ZIP_DEFLATED) as bundle:
            for p in sorted(a.out.glob("*.json")): bundle.write(p,p.name)
        print("Results bundle:",a.out/"code-results.zip",flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","raw","q4","hybrid","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--lock-sha",required=True)
    p.add_argument("--workspace-gib",type=float,default=32)
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args()
    if a.threads<1 or not np.isfinite(a.workspace_gib) or a.workspace_gib<=0:
        p.error("positive finite resource budget required")
    torch.set_num_threads(a.threads)
    refine(a)


if __name__=="__main__": main()
