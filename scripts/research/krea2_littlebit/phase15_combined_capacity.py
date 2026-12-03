"""Combined Test A: guarded matched rank/resolution grid, no FWHT or learning claims."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile
from phase11_portable_lora import ROOT,BASE,RAW_SHA,REFINED_SHA,sha,read,write,verify,item_stem,cache_inventory
from phase13_capacity import parent_inputs,capacity_template,residency,LIMIT,PARENT_SHA,MIB

CONFIGS=((32,1024),(64,1024),(128,1024),(32,1248),(32,1440),(64,1248))
LABELS=("native-int8","refined-int4")
DEPENDENCIES={(64,1024):((32,1024),),(128,1024):((64,1024),),
              (32,1248):((32,1024),),(32,1440):((32,1248),),
              (64,1248):((64,1024),(32,1248))}

def name(rank,side,label): return f"r{rank}-{side}-{label}"

def blocked(rank,side,label,arms):
    for r,s in DEPENDENCIES.get((rank,side),()):
        k=name(r,s,label)
        if not arms.get(k,{}).get("safe_for_descent"):
            return "prerequisite not safe: "+k
    return None

def headroom(rec,baseline):
    if rec.get("status")!="finished": return rec.get("status","missing")
    if rec["minimum_step_end_free_bytes"]<1024*MIB: return "less than 1 GiB sampled free"
    w=rec.get("wddm_memory",{}).get("peak_shared_bytes")
    b=baseline.get("wddm_memory",{}).get("peak_shared_bytes")
    if os.name=="nt" and (w is None or b is None): return "missing Windows shared-memory evidence"
    if w is not None and b is not None and w>b+512*MIB: return "shared memory grew more than 512 MiB"
    return None

def config_text(original,side,cache):
    text,n=re.subn(r"(?m)^resolution\s*=\s*[^\n]+$",f"resolution = [{side}, {side}]",original)
    if n!=1: raise ValueError("expected one resolution")
    text,n=re.subn(r"(?m)^cache_directory\s*=\s*[^\n]+$",lambda _: "cache_directory = "+json.dumps(str(cache)),text)
    if n!=1: raise ValueError("expected one cache directory")
    return text

def check_trace(trace,reference,train,held,side,complete=True):
    rows=trace["steps"]
    if not 0<=len(rows)<=LIMIT or (complete and len(rows)!=LIMIT) or trace["completed_updates"]!=len(rows) or len(set(trace["modules"]))!=224 or not trace["initial_sha256"] or trace["validation"]:
        raise ValueError("invalid grid trace")
    if reference and any(trace[k]!=reference[k] for k in ("initial_sha256","modules")):
        raise ValueError("paired init mismatch")
    lo,hi=(800000,1200000) if side==1024 else (side**2*.8,side**2*1.2)
    for i,r in enumerate(rows):
        if r["step"]!=i+1 or len(r["items"])!=1 or not r["input_sha256"] or not all(math.isfinite(r[k]) for k in ("loss","seconds","timestep")) or r["seconds"]<=0 or not 0<=r["timestep"]<=1:
            raise ValueError("invalid step")
        if not lo<=r["pixels"]<=hi or r["tokens"]<=0 or r["tokens"]%256: raise ValueError("realized resolution mismatch")
        stem=item_stem(r["items"][0],train|held)
        if stem not in train or stem in held: raise ValueError("holdout leakage")
        if reference and i<len(reference["steps"]) and any(r[k]!=reference["steps"][i][k] for k in ("items","input_sha256","timestep","pixels","tokens")):
            raise ValueError("paired input mismatch")
    return min(len(rows),len(reference["steps"])) if reference else 0

def run(parent,out):
    from filelock import FileLock
    from compression_suite import commands,stream
    from fit_queue import OOM_EXIT,arg,set_arg
    from research_trace import fingerprint
    import torch
    import q4_execution as ex
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.families.registry import get
    from fizgig.families.cache_preflight import scan
    parent=parent.resolve(); out=out.resolve()
    if parent==out or parent in out.parents or out in parent.parents: raise ValueError("separate output required")
    if os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING") is not None: raise ValueError("unset experimental ring override")
    with FileLock(str(parent/"phase12.lock"),timeout=0):
        r,train,held=parent_inputs(parent)
        template=capacity_template(r["template"])
        hold=(parent/"holdout.json").read_bytes()
        rows=read(parent/"reviewed-sources.json")["sources"]
        refined=next(p for p,h in r["model_hashes"].items() if h==REFINED_SHA)
        vae=arg(template,"--vae"); te=arg(template,"--text_encoder")
        out.mkdir(parents=True,exist_ok=False)
        rp=out/"combined-capacity-report.json"
        report={"protocol":"q4-combined-capacity-v1","status":"running","promotion_allowed":False,
                "parent_sha256":PARENT_SHA,"configs":CONFIGS,"limit":LIMIT,"arms":{},"skipped":{},
                "cache_sets":{},"scope":"matched short capacity probes only; no FWHT, preview or quality scoring; 26 swaps, 256 MiB Q4 replay cache"}
        start=time.monotonic()
        def save(): write(rp,report)
        save()
        caches={1024:(parent/"dataset.toml",read(parent/"cache-hashes.json"))}
        snapshots={1024:r["arms"]["native-int8"]["snapshot_fingerprint"]}
        def prepare(side):
            if side in caches: return caches[side]
            folder=out/f"resolution-{side}"; folder.mkdir()
            cache=folder/"cache"; cache.mkdir()
            cfg=folder/"dataset.toml"
            cfg.write_text(config_text((parent/"dataset.toml").read_text(encoding="utf-8"),side,cache),encoding="utf-8")
            for stage,model in (("latents",vae),("text",te)):
                print(f"[combined capacity] {side} cache {stage}",flush=True)
                rc=stream([sys.executable,"-u",str(ROOT/"src/fizgig/families/cache.py"),"--family","krea2","--stage",stage,
                           "--dataset_config",str(cfg),"--model",model,"--batch_size","1","--skip_existing","--holdout_cache"],folder/(stage+".log"),ROOT)
                if rc: raise RuntimeError(f"{side} cache stage failed: {stage}, rc={rc}")
            checked=scan(get("krea2"),cfg.read_text(encoding="utf-8"),vae_model=vae,text_model=te)
            if checked is None or checked["checked"]!=60 or checked["latents"] or checked["text"]: raise ValueError("new cache preflight failed")
            hashes=cache_inventory(cache,rows,[])
            write(folder/"cache-hashes.json",hashes)
            report["cache_sets"][str(side)]={"config_sha256":sha(cfg),"inventory_sha256":sha(folder/"cache-hashes.json"),"files":len(hashes)}
            save(); caches[side]=(cfg,hashes); return caches[side]
        try:
            for rank,side in CONFIGS:
                ref=None; ref_path=None
                for label in LABELS:
                    key=name(rank,side,label)
                    reason=blocked(rank,side,label,report["arms"])
                    if reason:
                        report["skipped"][key]=reason; save(); continue
                    cfg,hashes=prepare(side)
                    for p,h in hashes.items(): verify(p,h)
                    dest=out/key
                    base="int8" if label==LABELS[0] else ex.NAME
                    args=list(template); set_arg(args,"--dataset_config",cfg); set_arg(args,"--network_dim",rank); set_arg(args,"--network_alpha",rank)
                    args=commands(args,dest,hold,base,"muon_me",26,LIMIT)
                    result=dest/"attempt.json"
                    cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),
                         "--repo",str(ROOT),"--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,
                         "--result",str(result),"--limit",str(LIMIT),"--capacity","--rotation-study","--capacity-grid",
                         "--grid-rank",str(rank),"--grid-side",str(side)]
                    if label==LABELS[1]:
                        cmd+=["--archive",refined,"--archive-sha",REFINED_SHA,"--speed-mode","reuse_rotation","--cache-mib","256"]
                    # A complete reference lets the worker reject mismatches before training.
                    if ref_path and len(ref["steps"])==LIMIT: cmd+=["--reference",str(ref_path)]
                    report["arms"][key]={"status":"running"}; save()
                    print("[combined capacity]",key,flush=True)
                    rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                    rec=read(result) if result.is_file() else {}
                    rr=report["arms"][key]={**rec,"returncode":rc}; save()
                    stopped=(rc,rec.get("status")) in ((OOM_EXIT,"cuda_oom"),(87,"capacity_guard"))
                    if not stopped and (rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME"):
                        raise RuntimeError("unexpected arm failure: "+key)
                    tp=dest/"combined-trace.json"
                    if tp.is_file():
                        trace=read(tp); rr["paired_updates"]=check_trace(trace,ref,train,held,side,not stopped); rr["trace_sha256"]=sha(tp)
                        if ref is None: ref=trace; ref_path=tp
                    elif not stopped: raise ValueError("missing trace")
                    if stopped:
                        rr["safe_for_descent"]=False; rr["stop_reason"]=rec["status"]; save(); continue
                    if (rec["grid_rank"],rec["grid_side"])!=(rank,side) or rec["residency"]!=residency(rec["stream"],26): raise ValueError("grid residency mismatch")
                    if rec["raw_sha256"]!=RAW_SHA or rec["archive_sha256"]!=(REFINED_SHA if label==LABELS[1] else None): raise ValueError("archive mismatch")
                    if label==LABELS[1]:
                        if rec["packed_projections"]!=224 or rec["packed_bytes"]!=6457393152 or rec["speed_mode"]!="reuse_rotation": raise ValueError("packed inventory/mode mismatch")
                        if any(s["operations"].get("rotation_hits")!=224 for s in trace["steps"]): raise ValueError("unexpected rotation hit count")
                    baseline=report["arms"][name(32,1024,label)]
                    if any(rec[k]!=baseline[k] for k in ("optimizer_groups","device_name","torch_version","physical_vram_bytes")): raise ValueError("runtime mismatch")
                    snap=fingerprint(torch.load(dest/".fizgig_val_adapter.pt",map_location="cpu",weights_only=True))
                    if side in snapshots and snap!=snapshots[side]: raise ValueError("heldout snapshot mismatch")
                    snapshots[side]=snap; rr["snapshot_fingerprint"]=snap
                    verify(dest/"adapter.safetensors",rec["final_sha256"])
                    rr["stop_reason"]=headroom(rec,baseline); rr["safe_for_descent"]=rr["stop_reason"] is None
                    save()
            parent_inputs(parent)
            for cfg,hashes in caches.values():
                for p,h in hashes.items(): verify(p,h)
            report["status"]="completed"
        except BaseException as e:
            report.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "error",error=str(e)); raise
        finally:
            report["seconds"]=time.monotonic()-start; save()
            with zipfile.ZipFile(out/"combined-capacity-results.zip","w",zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".toml",".log") and "cache" not in p.relative_to(out).parts: z.write(p,p.relative_to(out).as_posix())
            print("Results:",out/"combined-capacity-results.zip",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=BASE/"q4-expanded-v1/extended-learning-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/combined-capacity-v1")
    a=p.parse_args(); return run(a.parent,a.out)

if __name__=="__main__":
    sys.exit(main())
