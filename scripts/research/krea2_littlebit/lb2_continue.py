"""Continue calibrated LB2 archives at fixed bytes: scales vs signs."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

import lb2_budget_sweep as sweep
import lb2_budget_core as budget
import lb2_continue_core as core
import native_codec as codec
import binary_rank_screen as base
import binary_qat_screen as e
import binary_qat_objective as h
from binary_qat_coverage import validate_bank, read_panel, pooled_fit, score
from fit_queue import atomic_json

PROTOCOL = "lb2-fixed-budget-continuation-v1"
CHOICES = ("matched512", "075")


def evaluate(w, dev, refs, pooled, wg, cs):
    return {"development":score(w,dev,refs,cs),
            "weight_error":e.error(w,cs),
            "pooled_fit_fp32":core.fit_metrics(wg,pooled,cs)}


def run_projection(w,key,fit,dev,refs,args,row,source,raw_hash,save):
    m,n=w.shape
    wg=w.cuda()
    pooled=pooled_fit(wg,fit)
    row.update(shape=[m,n],candidates={})
    for name in CHOICES:
        rec=source["candidates"][name]
        plan=budget.plans(m,n,args.max_rank)[name]
        if rec["status"]!="finished" or rec["selected_step"]!=100 or any(
            rec[k]!=plan[k] for k in ("ranks","payload_bytes","cap_bytes")):
            raise ValueError("calibrated candidate identity mismatch")
        if rec["archive"]["payload_bytes"]!=rec["payload_bytes"]:
            raise ValueError("calibrated archive payload mismatch")
        ranks=rec["ranks"]
        initial=sweep.read_archive(args.calibrated,rec["archive"],key,(m,n),ranks,raw_hash)
        row["candidates"][name]={"source_archive":rec["archive"],"ranks":ranks,
                                "effective_bits":rec["effective_bits"],"payload_bytes":rec["payload_bytes"],
                                "cap_bytes":rec["cap_bytes"],"arms":{}}
        group=row["candidates"][name]
        baseline=evaluate(w,dev,refs,pooled,wg,initial)
        if not math.isclose(baseline["development"]["objective"],rec["development"]["objective"],rel_tol=1e-5,abs_tol=1e-8):
            raise ValueError("calibrated archive development parity failed")
        group["baseline"]=baseline
        save()
        for arm,lr in core.ARMS.items():
            print(key,name,arm,"starting",flush=True)
            paths=nn.ModuleList([sweep.PackedRestart(c) for c in initial]).cuda()
            core.reset_shadows(paths)
            restarted,nb=e.packed(paths,m,n)
            if nb!=rec["payload_bytes"] or any(not torch.equal(a,b) for c,d in zip(initial,restarted) for a,b in zip(c,d)):
                raise ValueError("continuation restart changed packed components")
            del restarted
            result={"status":"running","history":[],"sign_lr":lr,
                    "scale_lr":h.SCALE_LR,"shadow_magnitude":core.SHADOW}
            group["arms"][arm]=result
            best=None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            def record(ps,stats):
                nonlocal best
                cs,nb=e.packed(ps,m,n)
                if nb!=rec["payload_bytes"] or nb>rec["cap_bytes"]:
                    raise ValueError("continuation changed packed budget")
                entry={**stats,**evaluate(w,dev,refs,pooled,wg,cs),
                       "net_sign_changes":core.sign_counts(initial,cs)}
                if arm=="scale-only" and any(entry["net_sign_changes"]):
                    raise ValueError("scale-only sign planes changed")
                if stats["step"] in (100,200,300):
                    entry["archive"]=sweep.archive(args.out,f"{name}-{arm}-step{stats['step']}",key,(m,n),ranks,cs,raw_hash)
                result["history"].append(entry)
                if best is None or entry["development"]["objective"]<best[0]["development"]["objective"]:
                    best=(entry,cs)
                print(key,name,arm,"step",stats["step"],"dev",entry["development"]["objective"],
                      "fit",entry["pooled_fit_fp32"]["objective"],"sign changes",sum(entry["net_sign_changes"]),flush=True)
                save()
            record(paths,{"step":0,"cumulative_flips_per_element":[0.]*4})
            h.optimize(paths,wg,pooled,lr,warmup=core.WARMUP,steps=core.STEPS,
                       callback=record,seed=core.SEED,weights=core.WEIGHTS)
            changed=core.validate_history(result["history"],arm)
            entry,cs=best
            result.update(selected_step=entry["step"],development=entry["development"],
                          pooled_fit_fp32=entry["pooled_fit_fp32"],weight_error=entry["weight_error"],
                          selected_net_sign_changes=entry["net_sign_changes"],
                          any_sign_flips_during_run=changed,
                          sign_arm_effective=(changed if arm=="sign-enabled" else None),
                          archive=sweep.archive(args.out,f"{name}-{arm}-best",key,(m,n),ranks,cs,raw_hash))
            torch.cuda.synchronize()
            result.update(status="finished",seconds=time.monotonic()-start,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
            del paths,cs,best
            torch.cuda.empty_cache()
            save()
        # Prefix check: both methods are identical through 20 scale-only updates.
        a,b=(group["arms"][arm]["history"] for arm in core.ARMS)
        for i in (0,1):
            for metric in ("development","pooled_fit_fp32"):
                if not math.isclose(a[i][metric]["objective"],b[i][metric]["objective"],rel_tol=1e-5,abs_tol=1e-8):
                    raise ValueError("matched prefix parity failed")
        group["matched_prefix_parity"]=True
        group["sign_effect_observed"]=group["arms"]["sign-enabled"]["any_sign_flips_during_run"]
        save()
        del initial
    row["status"]="finished"
    save()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--stock",type=Path,required=True)
    ap.add_argument("--calibrated",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--max-rank",type=int,default=2048)
    a=ap.parse_args()
    if min(a.threads,a.max_rank)<1 or a.out.exists() or not torch.cuda.is_available():
        ap.error("CUDA, positive settings and fresh output directory required")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    a.out.mkdir(parents=True)
    start=time.monotonic()
    report={"protocol":PROTOCOL,"status":"running","torch":torch.__version__,
            "device":torch.cuda.get_device_name(0),"keys":list(sweep.KEYS),"finalists":list(CHOICES),
            "threads":a.threads,"max_rank_per_path":a.max_rank,"arms":core.ARMS,
            "steps_per_arm":core.STEPS,"warmup":core.WARMUP,"seed":core.SEED,
            "shadow_magnitude":core.SHADOW,"scale_lr":h.SCALE_LR,
            "checkpoints":list(core.CHECKPOINTS),"objective_weights":list(core.WEIGHTS),
            "scope":"offline local actions on reused H3 bank; fresh Adam restart, no LoRA training",
            "confirmation_scored":False,"projections":[]}
    def save():
        report["seconds"]=time.monotonic()-start
        atomic_json(a.out/"report.json",report)
    try:
        if tuple(h.CHECKPOINTS)!=(20,50,100,150,200):
            raise ValueError("upstream checkpoint schedule changed")
        trace=json.loads((a.stock/"trace.json").read_text(encoding="utf-8"))
        prep=json.loads((a.stock/"prepare.json").read_text(encoding="utf-8"))
        raw_hash=codec.sha256(a.raw)
        if trace.get("case")!="stock" or prep.get("status")!="stock_verified" or prep["raw_sha256"]!=raw_hash:
            raise ValueError("verified stock and raw BF16 identity required")
        split=validate_bank(a.stock,trace)
        identity={k:[{"file":r["file"],"step":r["step"],"sha256":r["sha256"]} for r in records]
                  for k,records in split.items()}
        path=a.calibrated/"report.json"
        source_hash=codec.sha256(path)
        source=json.loads(path.read_text(encoding="utf-8"))
        if (source["protocol"],source["stage"],source["status"],source["raw_sha256"],source["split"],
            source["keys"],source["finalists"],source["max_rank_per_path"],source["steps"])!=(
            sweep.PROTOCOL,"calibrate","completed",raw_hash,identity,list(sweep.KEYS),list(CHOICES),a.max_rank,100):
            raise ValueError("incompatible calibrated report")
        if [r["key"] for r in source["projections"]]!=list(sweep.KEYS) or any(
            r["status"]!="finished" or set(r["candidates"])!=set(CHOICES) for r in source["projections"]):
            raise ValueError("calibrated projection inventory mismatch")
        report.update(raw_sha256=raw_hash,split=identity,calibrated_report_sha256=source_hash,
                      screen_sha256=source["screen_sha256"])
        save()
        root=Path(__file__).resolve().parents[3]
        int8=codec.import_file("lb2_cont_int8",root/"src/fizgig/modules/int8_train.py")
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw:
            for key,old in zip(sweep.KEYS,source["projections"]):
                w=raw.get_tensor(key)
                if w.dtype!=torch.bfloat16 or w.ndim!=2 or not torch.isfinite(w).all() or old["shape"]!=list(w.shape):
                    raise ValueError("finite matching raw BF16 matrix required")
                m,n=w.shape
                fit=[read_panel(a.stock,key,r,trace,m,n) for r in split["fit"]]
                dev=[read_panel(a.stock,key,r,trace,m,n) for r in split["development"]]
                native=codec.stock_layer(w,int8)
                refs=[base.refs(w,c,native) for c in dev]
                row={"key":key,"status":"running"}
                report["projections"].append(row)
                run_projection(w,key,fit,dev,refs,a,row,old,raw_hash,save)
                del w,fit,dev,native,refs
                torch.cuda.empty_cache()
        if codec.sha256(a.raw)!=raw_hash or codec.sha256(path)!=source_hash:
            raise ValueError("raw or calibrated report changed")
        for records in identity.values():
            for r in records:
                if codec.sha256(a.stock/r["file"])!=r["sha256"]:
                    raise ValueError("capture changed")
        for row in source["projections"]:
            for rec in row["candidates"].values():
                if codec.sha256(a.calibrated/rec["archive"]["file"])!=rec["archive"]["sha256"]:
                    raise ValueError("source archive changed")
        arms=[arm for row in report["projections"] for group in row["candidates"].values() for arm in group["arms"].values()]
        if len(arms)!=8 or any(v["status"]!="finished" for v in arms):
            raise ValueError("incomplete continuation arms")
        report["completed_arms"]=len(arms)
        report["sign_enabled_arms_with_flips"]=sum(bool(v["sign_arm_effective"]) for v in arms)
        report["status"]="completed"
    except BaseException as exc:
        report.update(status="error",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__=="__main__":
    main()
