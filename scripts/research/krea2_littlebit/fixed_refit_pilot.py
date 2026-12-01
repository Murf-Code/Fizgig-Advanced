"""Bounded real-shape pilot; no accuracy selection, confirmation, or publication."""
import argparse
import gc
import json
import math
from pathlib import Path
import time
import torch
from safetensors import safe_open
import fixed_format_refit as core
import fixed_refit_screen as screen
from fixed_refit_bank import load_plan,sha,PROTOCOL,TIMESTEPS,pilot_cluster
from fit_queue import atomic_json
from hadamard_combined_core import Fit

KEY="blocks.27.mlp.down.weight"

def read_pilot(folder,plan):
    data=json.loads((folder/"bank.json").read_text(encoding="utf-8"))
    if (data.get("status")!="completed" or data.get("protocol")!=PROTOCOL
        or data.get("split")!="pilot" or data.get("plan_sha256")!=plan["plan_sha256"]
        or data.get("raw_sha256")!=plan["raw_sha256"] or data.get("keys")!=list(core.KEYS)
        or data.get("teacher")!="frozen-raw-bf16-no-adapters"):
        raise ValueError("invalid pilot capture bank")
    want=pilot_cluster(plan); seen=set()
    for r in data["records"]:
        i=r["stratum"]; p=folder/r["file"]
        if (r["cluster"]!=want or i not in range(len(TIMESTEPS)) or i in seen
            or r["timestep"]!=TIMESTEPS[i] or p.resolve().parent!=folder.resolve()
            or sha(p)!=r["sha256"] or r.get("free_bytes",0)<512*2**20
            or not math.isfinite(r.get("seconds",float("nan"))) or r["seconds"]<=0):
            raise ValueError("pilot identity, coverage or memory check failed")
        seen.add(i)
    if seen!=set(range(len(TIMESTEPS))): raise ValueError("incomplete pilot")
    return data

def run(a):
    import psutil
    if a.out.exists(): raise FileExistsError(a.out)
    plan=load_plan(a.plan); hashes=screen.verify_controls(a,plan)
    bank=read_pilot(a.bank,plan)
    report={"status":"running","protocol":"fixed-refit-pilot-v1","promotion_allowed":False,
            "plan_sha256":plan["plan_sha256"],"controls":hashes,"key":KEY,
            "capture_count":len(bank["records"]),"capture_seconds":[r["seconds"] for r in bank["records"]],
            "minimum_capture_end_free_bytes":min(r["free_bytes"] for r in bank["records"]),
            "gpu_peak_allocated_bytes":bank["peak_allocated_bytes"],"gpu_peak_reserved_bytes":bank["peak_reserved_bytes"],
            "formats":{}}
    atomic_json(a.out,report)
    try:
        for kind in screen.FORMATS:
            start=time.perf_counter()
            with safe_open(str(a.raw),framework="pt",device="cpu") as raw,safe_open(str(getattr(a,kind)),framework="pt",device="cpu") as arch:
                spec=screen.check_archive(arch,hashes["raw"],kind)[KEY]
                m,n=spec["shape"]
                # Check full planned panel budget before allocating even the smaller pilot.
                estimate=screen.check_workspace(m,n,len(plan["splits"]["fit"])*len(TIMESTEPS)*16,32*2**30)
                z=screen.teacher(raw,KEY,spec); p=arch.get_tensor(KEY)
                q,s,high=core.unpack_payload(p,spec)
                if not torch.equal(core.pack_payload(p,spec,q,s,high),p):
                    raise ValueError("full-size control roundtrip mismatch")
                pan=screen.panels(a.bank,bank,KEY,z)
                x,g=core.normalized_panels(z,pan); del pan
                fit=Fit(z,x,g,core.WEIGHTS,device=z.device,dtype=z.dtype)
                t=time.perf_counter()
                ss,scale=core.refit_scales(fit,q,s,high,maxiter=2)
                scale_seconds=time.perf_counter()-t
                t=time.perf_counter()
                qq,code=core.sweep(fit,q,ss,high,max_blocks=1)
                sweep_seconds=time.perf_counter()-t
                core.pack_payload(p,spec,qq,ss,high)
                report["formats"][kind]={"status":"completed","shape":[m,n],"actual_panel_rows":len(x),
                    "full_fit_workspace_estimate_bytes":estimate,"scale_iterations_limit":2,
                    "code_row_blocks_limit":1,"scale_seconds":scale_seconds,"sweep_seconds":sweep_seconds,
                    "seconds":time.perf_counter()-start,"fit_only_scale":scale,"fit_only_sweep":code,
                    "rss_at_end_bytes":psutil.Process().memory_info().rss}
                del z,p,q,s,high,x,g,fit,ss,qq
                gc.collect()
                atomic_json(a.out,report)
                print("[accuracy pilot]",kind,"full-shape checks complete",flush=True)
        screen.verify_controls(a,plan)
        report["status"]="completed"
        report["scope"]="resource/codec smoke only; not independent accuracy or a full-workload timing measurement"
    except BaseException as exc:
        report.update(status="error",error=str(exc)); raise
    finally:
        atomic_json(a.out,report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","q4","hybrid","plan","bank","out"): p.add_argument("--"+k,type=Path,required=True)
    for k in ("q4-sha","hybrid-sha"): p.add_argument("--"+k,required=True)
    torch.set_num_threads(8)
    run(p.parse_args())

if __name__=="__main__": main()
