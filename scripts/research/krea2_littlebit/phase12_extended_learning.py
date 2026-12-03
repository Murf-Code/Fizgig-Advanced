"""Phase 12: fixed five-epoch three-arm experiment, with common BF16 checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from phase11_portable_lora import (ROOT,BASE,RAW_SHA,Q4_SHA,LOCK_SHA,REFINED_SHA,ARMS,MODE,CACHE_MIB,
    sha,digest,read,write,verify,select_sources,validate_sources,stage_sources,cache_inventory,item_stem,
    check_trace,check_transfer,trainer_args,parent_plans as phase11_parents)
from phase12_visual import PROMPT_TEMPLATE,validate_prompts
TRAIN,HOLD,LIMIT=50,10,250
PHASE11_REPORT_SHA="893540da42fac73b43cada2695f0273fbc7deff12aae0a71d1fc0729addd3794"

def parent_plans(expanded):
    old=phase11_parents(expanded)
    prior=expanded/"portable-lora-v1"
    rp=prior/"phase11-report.json"; verify(rp,PHASE11_REPORT_SHA); report=read(rp)
    selection=prior/"reviewed-sources.json"; verify(selection,report["selection_sha256"])
    rows=read(selection)["sources"]; caches=read(prior/"cache-hashes.json")
    if len(rows)!=20 or len(caches)!=40: raise ValueError("incomplete Phase 11 exclusion inventory")
    items=[]
    for row in rows:
        stem=Path(row["source"]).stem
        prefix=stem+"_"
        found=[(f,h) for f,h in caches.items() if Path(f).name.startswith(prefix) and Path(f).name.endswith("_krea2drv.safetensors")]
        if len(found)!=1: raise ValueError("missing prior latent hash")
        verify(*found[0])
        items.append({"source_sha256":row["source_sha256"],"latent_sha256":found[0][1]})
    return [*old,{"items":items}]

def bundle(out):
    tmp=out/"phase12-results.tmp"; target=out/"phase12-results.zip"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            rel=f.relative_to(out)
            if f.is_file() and f.suffix in (".json",".log",".toml",".png") and not {"selected-images","cache"}&set(rel.parts):
                z.write(f,rel.as_posix())
    os.replace(tmp,target)
    return target

def run(a):
    import torch
    import fixed_refit_q4_confirm as confirm
    from filelock import FileLock
    from compression_suite import commands,stream
    from research_trace import fingerprint
    import q4_execution as ex
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.training import holdout
    from fizgig.families.registry import get
    from fizgig.families.cache_preflight import scan
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/"phase12.lock"),timeout=0):
        old=parent_plans(a.expanded)
        selection=out/"reviewed-sources.json"
        if not selection.exists():
            if not a.prepare_only: raise ValueError("Run --prepare-only and review the staged subset first")
            rows=select_sources(a.images,{v["source_sha256"] for p in old for v in p["items"]},train=TRAIN,hold=HOLD,domain="phase12-v1")
            write(selection,{"sources":rows,"protocol":"phase12-source-v1"})
        else:
            rows=read(selection)["sources"]
        if any(Path(r["source"]).parent!=a.images for r in rows): raise ValueError("source folder changed")
        validate_sources(rows,old,train=TRAIN,hold=HOLD)
        folder=stage_sources(out,rows)
        print("Selected 50 training + 10 held-out originals:",folder,flush=True)
        for r in rows: print(r["role"],Path(r["source"]).name,flush=True)
        prompt_path=out/"visual-prompts.json"
        if a.prepare_only:
            if not prompt_path.exists(): write(prompt_path,PROMPT_TEMPLATE)
            print("Review staged sources, then edit and approve:",prompt_path,flush=True)
            return 0
        prompts=read(prompt_path); validate_prompts(prompts)
        prompt_hash=sha(prompt_path)
        if not a.reviewed_fresh_originals: raise ValueError("Review selected originals for near duplicates; then pass --reviewed-fresh-originals")
        rp=out/"phase12-report.json"
        if rp.exists(): raise FileExistsError("Phase 12 already started; use a new explicit output for a separately declared run")
        report={"protocol":"q4-extended-learning-v1","status":"running","promotion_allowed":False,
                "numerical_gate":"failed","limit":LIMIT,"mode":MODE,"cache_mib":CACHE_MIB,"arms":{},
                "source_review_attested":True,"selection_sha256":sha(selection),"prompt_sha256":prompt_hash,"epochs":5,"train_seed":43,"checkpoint_epochs":[1,3,5]}
        start=time.monotonic()
        def save():
            report["seconds"]=time.monotonic()-start; write(rp,report)
        save()
        try:
            print("[Phase 12] verifying immutable model files and 224 payloads",flush=True)
            lock,candidate,_=confirm.inputs(a)
            if lock["controls"]["raw"]!=RAW_SHA or lock["controls"]["q4"]!=Q4_SHA or lock["archive_sha256"]!=REFINED_SHA:
                raise ValueError("unexpected model identity")
            fixed={str(a.raw):RAW_SHA,str(a.q4):Q4_SHA,str(candidate):REFINED_SHA,
                   str(a.expanded/"expanded-lock.json"):LOCK_SHA,str(a.vae):sha(a.vae),str(a.te):sha(a.te)}
            report["model_hashes"]=fixed
            report["revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
            held=[folder/Path(r["source"]).name for r in rows if r["role"]=="holdout"]
            held_stems={p.stem.casefold() for p in held}
            train_stems={Path(r["source"]).stem.casefold() for r in rows if r["role"]=="train"}
            hp=out/"holdout.json"; hold_bytes=holdout.content(held,[p.name for p in held],"picked","Phase 12 fixed holdout").encode()
            hp.write_bytes(hold_bytes)
            cache=out/"cache"; cache.mkdir(exist_ok=True)
            cfg=out/"dataset.toml"
            cfg.write_text('[general]\nresolution = [1024, 1024]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\nholdout_file = '+json.dumps(str(hp))+'\n[[datasets]]\nimage_directory = '+json.dumps(str(folder))+'\ncache_directory = '+json.dumps(str(cache))+'\n',encoding="utf-8")
            for stage,model in (("latents",a.vae),("text",a.te)):
                print("[Phase 12] cache "+stage,flush=True)
                rc=stream([sys.executable,"-u",str(ROOT/"src/fizgig/families/cache.py"),"--family","krea2","--stage",stage,
                           "--dataset_config",str(cfg),"--model",str(model),"--batch_size","1","--skip_existing","--holdout_cache"],out/(stage+".log"),ROOT)
                if rc: raise RuntimeError("cache failed: "+stage)
            result=scan(get("krea2"),cfg.read_text(encoding="utf-8"),vae_model=str(a.vae),text_model=str(a.te))
            if result is None or result["checked"]!=TRAIN+HOLD or result["latents"] or result["text"]: raise ValueError("cache provenance preflight failed")
            caches=cache_inventory(cache,rows,old); write(out/"cache-hashes.json",caches)
            template=trainer_args(a,cfg,out,epochs=5,seed=43,hold=HOLD)
            report["template"]=template; save()
            reference=None; reference_path=None; snapshot_hash=None; snapshot_path=None; adapters={}; checkpoints={1:{},3:{},5:{}}
            for label in ARMS:
                validate_sources(rows,old,train=TRAIN,hold=HOLD); stage_sources(out,rows)
                for p,h in caches.items(): verify(p,h)
                if hp.read_bytes()!=hold_bytes: raise ValueError("parent holdout changed")
                dest=out/label
                base="int8" if label==ARMS[0] else ex.NAME
                args=commands(template,dest,hold_bytes,base,"muon_me",26,LIMIT)
                result=dest/"attempt.json"
                cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),"--repo",str(ROOT),
                     "--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,"--result",str(result),
                     "--limit",str(LIMIT),"--phase12"]
                if base!="int8":
                    path=a.q4 if label==ARMS[1] else candidate
                    cmd+=["--archive",str(path),"--archive-sha",Q4_SHA if label==ARMS[1] else REFINED_SHA,
                          "--speed-mode",MODE,"--cache-mib",str(CACHE_MIB)]
                if reference_path: cmd+=["--reference",str(reference_path)]
                report["arms"][label]={"status":"running"}; save()
                print("[Phase 12] "+label,flush=True)
                rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                rec=read(result) if result.is_file() else {}
                report["arms"][label]={**rec,"returncode":rc}; save()
                if rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME":
                    raise RuntimeError("arm failed: "+label)
                if reference and (rec["optimizer_groups"]!=report["arms"][ARMS[0]]["optimizer_groups"] or rec["stream"]!=report["arms"][ARMS[0]]["stream"]):
                    raise ValueError("optimizer or stream mismatch")
                trace_path=dest/"combined-trace.json"; trace=read(trace_path)
                check_trace(trace,reference,train_stems,held_stems,limit=LIMIT,passes=5)
                if [v['update'] for v in trace['validation']]!=[0,50,100,150,200]: raise ValueError('missing epoch validation')
                snap_path=dest/".fizgig_val_adapter.pt"; snap=torch.load(snap_path,map_location="cpu",weights_only=True)
                if len(snap["wanted"])!=HOLD or {item_stem(x,held_stems) for x in snap["wanted"]}!=held_stems or set(snap["wanted"])!=set(snap["batches"]) or snap["ts"]!=[.125,.375,.625,.875] or snap["seed"]!=42:
                    raise ValueError("invalid actual held-out snapshot")
                sig=fingerprint(snap)
                if reference is None:
                    reference=trace; reference_path=trace_path; snapshot_hash=sig; snapshot_path=snap_path
                elif sig!=snapshot_hash: raise ValueError("paired holdout snapshot mismatch")
                adapter=dest/"adapter.safetensors"; verify(adapter,rec["final_sha256"])
                adapters[label]=str(adapter)
                for epoch in (1,3,5):
                    ck=adapter if epoch==5 else dest/f"adapter-{epoch:06d}.safetensors"
                    checkpoints[epoch][label]=str(ck)
                report["arms"][label]["checkpoint_hashes"]={str(epoch):sha(checkpoints[epoch][label]) for epoch in checkpoints}
                report["arms"][label].update(trace_sha256=sha(trace_path),snapshot_fingerprint=sig); save()
            report["transfer"]={}
            # Single BF16 load, one baseline and nine saved checkpoints.
            all_adapters={f"epoch{epoch}-{label}":path for epoch,group in checkpoints.items() for label,path in group.items()}
            for epoch,group in checkpoints.items():
                for label,path in group.items(): verify(path,report["arms"][label]["checkpoint_hashes"][str(epoch)])
            manifest=out/"transfer-input.json"
            write(manifest,{"raw":str(a.raw),"raw_sha256":RAW_SHA,"snapshot":str(snapshot_path),
                            "snapshot_fingerprint":snapshot_hash,"adapters":all_adapters,"preview":False})
            result=out/"transfer-bf16.json"
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("combined_transfer.py")),"--repo",str(ROOT),
                       "--manifest",str(manifest),"--precision","bf16","--out",str(result)],out/"transfer-bf16.log",ROOT)
            if rc: raise RuntimeError("common BF16 transfer failed")
            transfer=read(result)
            if set(transfer["scores"])!={"no_adapter",*all_adapters}: raise ValueError("missing checkpoint transfer")
            for epoch,group in checkpoints.items():
                scores={"no_adapter":transfer["scores"]["no_adapter"],**{label:transfer["scores"][f"epoch{epoch}-{label}"] for label in group}}
                panel={**transfer,"scores":scores}
                check_transfer(panel,group,snapshot_hash,hold=HOLD)
                report["transfer"][str(epoch)]=panel
            save()
            # Numerical report saved before visual work. Visual process uses three fixed prompts, three seeds.
            verify(prompt_path,prompt_hash)
            visual_manifest=out/"visual-input.json"
            write(visual_manifest,{"raw":str(a.raw),"raw_sha256":RAW_SHA,"vae":str(a.vae),"vae_sha256":fixed[str(a.vae)],
                 "te":str(a.te),"te_sha256":fixed[str(a.te)],"prompts":prompts,"prompt_sha256":prompt_hash,
                 "adapters":adapters,"adapter_sha256":{label:report["arms"][label]["final_sha256"] for label in ARMS}})
            report["status"]="numerical_completed"; save()
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("phase12_visual.py")),
                       "--manifest",str(visual_manifest),"--out",str(out/"visual")],out/"visual.log",ROOT)
            if rc: raise RuntimeError("visual benchmark failed; numerical transfer is preserved")
            visual=read(out/"visual/visual-report.json")
            if visual.get("status")!="completed" or len(visual.get("images",{}))!=36: raise ValueError("incomplete visual panel")
            report["visual"]=visual
            for name,h in visual["images"].items(): verify(out/"visual"/name,h)
            for epoch,group in checkpoints.items():
                for label,path in group.items(): verify(path,report["arms"][label]["checkpoint_hashes"][str(epoch)])
            verify(prompt_path,prompt_hash)
            for p,h in {**fixed,**caches}.items(): verify(p,h)
            validate_sources(rows,old,train=TRAIN,hold=HOLD); stage_sources(out,rows)
            if sha(selection)!=report["selection_sha256"]: raise ValueError("source selection changed")
            report["status"]="completed"
        except BaseException as exc:
            report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc))
            raise
        finally:
            save(); print("Results bundle:",bundle(out),flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","images","vae","te"): p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--q4",type=Path,default=ROOT/"output_loras/q4-execution-v2/q4-execution.safetensors")
    p.add_argument("--expanded",type=Path,default=BASE/"q4-expanded-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/extended-learning-v1")
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only",action="store_true")
    modes.add_argument("--reviewed-fresh-originals",action="store_true")
    a=p.parse_args()
    for key in ("raw","images","vae","te","q4","expanded","out"): setattr(a,key,getattr(a,key).resolve())
    if a.out==a.images or a.images in a.out.parents: p.error("output must be outside input image folder")
    return run(a)

if __name__=="__main__":
    sys.exit(main())
