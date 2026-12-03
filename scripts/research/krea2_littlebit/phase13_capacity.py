"""Phase 13: short matched residency sweep, using immutable Phase 12 inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile
from phase11_portable_lora import ROOT,BASE,RAW_SHA,Q4_SHA,REFINED_SHA,ARMS,sha,read,write,verify,item_stem

LIMIT=12
SWAPS=(26,22,18,14)
MIB=2**20
PARENT_SHA="297cfa39e3e17057bb37a0ee94197829ed3ccb511890d2700e5ae781bcc12b74"
INPUT_HASHES={"dataset.toml":"7e34809fa3a80e2b82a16021292bbb454cac2fadde540cad5dbb1c01b713f675",
              "holdout.json":"65e65f8d5b2a1ddf2a937109a8717f3289d8f1d0c2bbe067057557dae7196766",
              "cache-hashes.json":"db60310e76e76e2939716b2ed88a366dda246d9b30c7a013006b0091a7c5533b"}

def residency(stream,swap):
    s,b=stream["streamed_blocks"],stream["ring_slots"]
    if stream["mode"]!="h2d-only" or b!=2 or s!=swap+b or not 0<s<=28:
        raise ValueError("unexpected H2D residency; refusing fallback")
    return {"streamed_blocks":s,"permanent_blocks":28-s,"ring_slots":b,
            "base_weight_block_equivalents":28-s+b}

def step_guard(steps):
    if steps[-1]["free_bytes"]<768*MIB: return "sampled CUDA headroom below 768 MiB"
    if len(steps)>=4 and all(r["seconds"]>30 for r in steps[-2:]):
        return "two consecutive post-warmup updates exceed 30 seconds"
    return None

def check_trace(t,reference,train,held):
    rows=t["steps"]
    if len(rows)!=LIMIT or t["completed_updates"]!=LIMIT or len(set(t["modules"]))!=224 or not t["initial_sha256"] or t["validation"]:
        raise ValueError("incomplete or unexpected capacity trace")
    if reference and any(t[k]!=reference[k] for k in ("initial_sha256","modules")):
        raise ValueError("paired initial adapter mismatch")
    for i,r in enumerate(rows):
        if r["step"]!=i+1 or len(r["items"])!=1 or not r["input_sha256"] or not all(math.isfinite(r[k]) for k in ("loss","seconds","timestep")) or r["seconds"]<=0:
            raise ValueError("invalid capacity step")
        if not 800000<=r["pixels"]<=1200000 or r["tokens"]<=0 or r["tokens"]%256 or not 0<=r["timestep"]<=1:
            raise ValueError("invalid capacity shape")
        stem=item_stem(r["items"][0],train|held)
        if stem not in train or stem in held: raise ValueError("nontraining item in probe")
        if reference and any(r[k]!=reference["steps"][i][k] for k in ("items","input_sha256","timestep","pixels","tokens")):
            raise ValueError("paired input mismatch")

def next_reason(rec,baseline,swap):
    if rec["minimum_step_end_free_bytes"]<1024*MIB: return "less than 1 GiB sampled free"
    if rec["median_step_seconds"]>1.25*baseline["median_step_seconds"]: return "over 25% slower than own 26-swap baseline"
    w=rec.get("wddm_memory",{}); bw=baseline.get("wddm_memory",{})
    shared=w.get("peak_shared_bytes"); start=bw.get("peak_shared_bytes")
    if shared is not None and start is not None and shared>start+512*MIB:
        return "shared GPU memory increased by more than 512 MiB"
    if swap==18 and (rec["minimum_step_end_free_bytes"]<2048*MIB or (os.name=="nt" and shared is None)):
        return "14-swap probe needs 2 GiB free and Windows shared-memory evidence"
    return None

def capacity_template(args):
    # Preserve holdout snapshot construction; worker disables its scoring afterward.
    args=list(args)
    if "--validation_loss" not in args: raise ValueError("holdout snapshot required")
    i=args.index("--max_train_epochs"); args[i+1]="2"
    return args

def parent_inputs(parent):
    rp=parent/"phase12-report.json"; verify(rp,PARENT_SHA); r=read(rp)
    if r["status"]!="completed" or r["protocol"]!="q4-extended-learning-v1": raise ValueError("completed Phase 12 required")
    for n,h in INPUT_HASHES.items(): verify(parent/n,h)
    p=parent/"reviewed-sources.json"; verify(p,r["selection_sha256"]); rows=read(p)["sources"]
    train=set(); held=set(); expected=set()
    for row in rows:
        source=Path(row["source"]); staged=parent/"selected-images"/source.name
        verify(staged,row["source_sha256"]); verify(staged.with_suffix(".txt"),row["caption_sha256"])
        expected.update((staged.name,staged.with_suffix(".txt").name))
        (train if row["role"]=="train" else held).add(staged.stem.casefold())
    if len(rows)!=60 or len(train)!=50 or len(held)!=10 or train&held or {p.name for p in (parent/"selected-images").iterdir()}!=expected:
        raise ValueError("source inventory changed")
    caches=read(parent/"cache-hashes.json")
    if len(caches)!=120 or {Path(p).resolve() for p in caches}!=set(p.resolve() for p in (parent/"cache").rglob("*.safetensors")):
        raise ValueError("cache inventory changed")
    for p,h in {**r["model_hashes"],**caches}.items(): verify(p,h)
    return r,train,held

def run(parent,out):
    from filelock import FileLock
    from compression_suite import commands,stream
    from fit_queue import OOM_EXIT,arg
    import q4_execution as ex
    import torch
    from research_trace import fingerprint
    if os.environ.get('FIZGIG_EXPERIMENTAL_STREAM_RING') is not None:
        raise ValueError('unset FIZGIG_EXPERIMENTAL_STREAM_RING for the fixed two-slot sweep')
    parent=parent.resolve(); out=out.resolve()
    if parent==out or parent in out.parents or out in parent.parents: raise ValueError("use separate capacity output")
    with FileLock(str(parent/"phase12.lock"),timeout=0):
        r,train,held=parent_inputs(parent)
        template=capacity_template(r["template"])
        if Path(arg(template,"--dataset_config")).resolve()!=parent/"dataset.toml": raise ValueError("parent path mismatch")
        hold=(parent/"holdout.json").read_bytes()
        raw=Path(arg(template,"--dit")); verify(raw,RAW_SHA)
        q4=next(p for p,h in r["model_hashes"].items() if h==Q4_SHA)
        refined=next(p for p,h in r["model_hashes"].items() if h==REFINED_SHA)
        out.mkdir(parents=True,exist_ok=False)
        rp=out/"phase13-report.json"
        report={"protocol":"q4-capacity-v1","status":"running","promotion_allowed":False,
                "parent_sha256":PARENT_SHA,"limit":LIMIT,"swaps":SWAPS,"arms":{},"skipped":{},
                "scope":"12 updates per fresh process; no validation or preview; not a learning-quality test"}
        start=time.monotonic()
        def save(): write(rp,report)
        save(); reference=None; reference_path=None; baselines={}; stop={}
        try:
            for swap in SWAPS:
                for label in ARMS:
                    name=f"{label}-swap{swap}"
                    if label in stop:
                        report["skipped"][name]=stop[label]; save(); continue
                    dest=out/name
                    base="int8" if label==ARMS[0] else ex.NAME
                    args=commands(template,dest,hold,base,"muon_me",swap,LIMIT)
                    result=dest/"attempt.json"
                    cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),
                         "--repo",str(ROOT),"--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,
                         "--result",str(result),"--limit",str(LIMIT),"--capacity"]
                    if label!=ARMS[0]:
                        cmd+=["--archive",q4 if label==ARMS[1] else refined,"--archive-sha",Q4_SHA if label==ARMS[1] else REFINED_SHA,
                              "--speed-mode","reuse","--cache-mib","256"]
                    if reference_path: cmd+=["--reference",str(reference_path)]
                    report["arms"][name]={"status":"running"}; save()
                    print("[Phase 13]",name,flush=True)
                    rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                    rec=read(result) if result.is_file() else {}
                    report["arms"][name]={**rec,"returncode":rc}; save()
                    if (rc,rec.get("status")) in ((OOM_EXIT,"cuda_oom"),(87,"capacity_guard")):
                        stop[label]=rec["status"]
                        if swap==26: raise RuntimeError("baseline unsafe: "+name)
                        continue
                    if rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME":
                        raise RuntimeError("unexpected arm failure: "+name)
                    if rec["residency"]!=residency(rec["stream"],swap): raise ValueError("residency mismatch")
                    native=report["arms"]["native-int8-swap26"]
                    if any(rec[k]!=native[k] for k in ("optimizer_groups","device_name","torch_version","physical_vram_bytes")):
                        raise ValueError("paired runtime mismatch")
                    if rec["raw_sha256"]!=RAW_SHA or rec["archive_sha256"]!=({"native-int8":None,"original-int4":Q4_SHA,"refined-int4":REFINED_SHA}[label]):
                        raise ValueError("base identity mismatch")
                    if label!=ARMS[0] and (rec["packed_projections"]!=224 or rec["packed_bytes"]!=6457393152):
                        raise ValueError("packed inventory mismatch")
                    snapshot=torch.load(dest/".fizgig_val_adapter.pt",map_location="cpu",weights_only=True)
                    sig=fingerprint(snapshot)
                    if sig!=r["arms"]["native-int8"]["snapshot_fingerprint"]: raise ValueError("holdout snapshot differs from Phase 12")
                    report["arms"][name]["snapshot_fingerprint"]=sig
                    tp=dest/"combined-trace.json"; t=read(tp)
                    check_trace(t,reference,train,held)
                    verify(dest/"adapter.safetensors",rec["final_sha256"])
                    report["arms"][name]["trace_sha256"]=sha(tp)
                    if reference is None: reference=t; reference_path=tp
                    if swap==26: baselines[label]=rec
                    reason=next_reason(rec,baselines[label],swap)
                    if reason: stop[label]=reason
                    save()
            parent_inputs(parent)
            report["status"]="completed"
        except BaseException as exc:
            report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc)); raise
        finally:
            report["seconds"]=time.monotonic()-start; save()
            with zipfile.ZipFile(out/"phase13-results.zip","w",zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".toml",".log"): z.write(p,p.relative_to(out).as_posix())
            print("Results:",out/"phase13-results.zip",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=BASE/"q4-expanded-v1/extended-learning-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/capacity-v1")
    a=p.parse_args(); return run(a.parent,a.out)

if __name__=="__main__": sys.exit(main())
