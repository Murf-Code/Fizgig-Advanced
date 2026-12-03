"""Phase 14: paired Q4 rotation reuse timing and separate diagnostic arms."""
import argparse
import os
from pathlib import Path
import statistics
import sys
import time
import zipfile
from phase13_capacity import parent_inputs,capacity_template,check_trace,residency,LIMIT,PARENT_SHA
from phase11_portable_lora import ROOT,BASE,RAW_SHA,REFINED_SHA,sha,read,write,verify

ARMS=(("native-int8",None,False),("refined-control","reuse",False),
      ("refined-shared","reuse_rotation",False),("native-profile",None,True),
      ("refined-profile","reuse",True),("shared-profile","reuse_rotation",True))

def summarize(trace,mode,profile):
    rows=trace["steps"][2:]
    ops=[r["operations"] for r in rows]
    keys=set().union(*(o.keys() for o in ops))-{"cuda_event_ms"}
    stats={k:statistics.median(o.get(k,0) for o in ops) for k in sorted(keys)}
    for o in ops:
        if mode and (o.get("forward_requests",0)<=0 or o.get("decode_calls",0)<=0 or
                     o.get("forward_rotations",0)+o.get("rotation_hits",0)!=o["forward_requests"]):
            raise ValueError("invalid rotation evidence")
        if mode=="reuse" and o.get("rotation_hits",0): raise ValueError("control shared rotation")
        if profile and not o.get("cuda_event_ms"): raise ValueError("missing CUDA events")
        if not profile and "cuda_event_ms" in o: raise ValueError("instrumented timing arm")
    if profile:
        keys=set().union(*(o["cuda_event_ms"].keys() for o in ops))
        stats["median_cuda_event_ms"]={k:statistics.median(o["cuda_event_ms"].get(k,0) for o in ops) for k in sorted(keys)}
    return stats

def run(parent,out):
    from filelock import FileLock
    from compression_suite import commands,stream
    from fit_queue import OOM_EXIT
    from research_trace import fingerprint
    import torch
    import q4_execution as ex
    parent=parent.resolve(); out=out.resolve()
    if parent==out or parent in out.parents or out in parent.parents: raise ValueError("separate output required")
    if os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING") is not None: raise ValueError("unset experimental ring override")
    with FileLock(str(parent/"phase12.lock"),timeout=0):
        r,train,held=parent_inputs(parent)
        template=capacity_template(r["template"])
        hold=(parent/"holdout.json").read_bytes()
        refined=next(p for p,h in r["model_hashes"].items() if h==REFINED_SHA)
        out.mkdir(parents=True,exist_ok=False)
        rp=out/"phase14-report.json"
        report={"protocol":"q4-rotation-study-v1","status":"running","promotion_allowed":False,
                "parent_sha256":PARENT_SHA,"limit":LIMIT,"arms":{},
                "scope":"12 matched updates each; first three count-only timing arms, last three diagnostic CUDA event arms. No quality claim."}
        start=time.monotonic()
        def save(): write(rp,report)
        save(); reference=None; reference_path=None; control_trace=None
        try:
            parity=out/'parity.json'
            rc=stream([sys.executable,'-u',str(Path(__file__).with_name('phase14_parity.py')),'--archive',refined,'--out',str(parity)],out/'parity.log',ROOT)
            report['parity']=read(parity) if parity.is_file() else {}
            save()
            if rc or report['parity'].get('status')!='passed': raise RuntimeError('CUDA same-input parity gate failed')
            for label,mode,profile in ARMS:
                dest=out/label; base=ex.NAME if mode else "int8"
                args=commands(template,dest,hold,base,"muon_me",26,LIMIT)
                result=dest/"attempt.json"
                cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),
                     "--repo",str(ROOT),"--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,
                     "--result",str(result),"--limit",str(LIMIT),"--capacity","--rotation-study"]
                if mode: cmd+=["--archive",refined,"--archive-sha",REFINED_SHA,"--speed-mode",mode,"--cache-mib","256"]
                if profile: cmd+=["--profile-operations"]
                if reference_path: cmd+=["--reference",str(reference_path)]
                report["arms"][label]={"status":"running"}; save()
                print("[Phase 14]",label,flush=True)
                rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                rec=read(result) if result.is_file() else {}
                report["arms"][label]={**rec,"returncode":rc}; save()
                if (rc,rec.get("status")) in ((OOM_EXIT,"cuda_oom"),(87,"capacity_guard")):
                    if label in ("native-int8","refined-control"): raise RuntimeError("unsafe baseline")
                    continue
                if rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME":
                    raise RuntimeError("arm failed: "+label)
                if rec["residency"]!=residency(rec["stream"],26) or rec["profile_operations"]!=profile or rec["speed_mode"]!=mode: raise ValueError("runtime contract mismatch")
                if rec["raw_sha256"]!=RAW_SHA or rec["archive_sha256"]!=(REFINED_SHA if mode else None): raise ValueError("archive mismatch")
                if mode and (rec["packed_projections"]!=224 or rec["packed_bytes"]!=6457393152): raise ValueError("packed inventory mismatch")
                native=report["arms"]["native-int8"]
                if any(rec[k]!=native[k] for k in ("optimizer_groups","device_name","torch_version","physical_vram_bytes")): raise ValueError("runtime mismatch")
                sig=fingerprint(torch.load(dest/".fizgig_val_adapter.pt",map_location="cpu",weights_only=True))
                if sig!=r["arms"]["native-int8"]["snapshot_fingerprint"]: raise ValueError("holdout mismatch")
                tp=dest/"combined-trace.json"; t=read(tp)
                check_trace(t,reference,train,held)
                verify(dest/"adapter.safetensors",rec["final_sha256"])
                rr=report["arms"][label]
                rr.update(trace_sha256=sha(tp),snapshot_fingerprint=sig,operations=summarize(t,mode,profile))
                if reference is None: reference=t; reference_path=tp
                if label=="refined-control": control_trace=t
                if label=="refined-shared":
                    rr["loss_differences"]=[a["loss"]-b["loss"] for a,b in zip(t["steps"],control_trace["steps"])]
                    from safetensors.torch import load_file
                    a=load_file(str(dest/"adapter.safetensors")); b=load_file(str(out/"refined-control/adapter.safetensors"))
                    rr["adapter_tensor_bitwise_equal"]=set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
                save()
            parent_inputs(parent)
            report["status"]="completed"
        except BaseException as e:
            report.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "error",error=str(e)); raise
        finally:
            report["seconds"]=time.monotonic()-start; save()
            with zipfile.ZipFile(out/"phase14-results.zip","w",zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".toml",".log"): z.write(p,p.relative_to(out).as_posix())
            print("Results:",out/"phase14-results.zip",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=BASE/"q4-expanded-v1/extended-learning-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/rotation-v1")
    a=p.parse_args(); return run(a.parent,a.out)

if __name__=="__main__": sys.exit(main())
