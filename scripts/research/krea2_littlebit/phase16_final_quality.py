"""Combined Test B: fixed ten-epoch three-arm qualification on fresh Ferwilder sources."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import uuid
import sys
import time
import zipfile
from phase11_portable_lora import (ROOT,BASE,RAW_SHA,Q4_SHA,LOCK_SHA,REFINED_SHA,ARMS,MODE,CACHE_MIB,
    sha,digest,read,write,verify,select_sources,validate_sources,stage_sources,cache_inventory,item_stem,
    check_trace,check_transfer,trainer_args,parent_plans as phase11_parents)
from phase12_extended_learning import parent_plans as prior_plans
from phase13_capacity import parent_inputs
import caption_panel as panel
TRAIN,HOLD,LIMIT=22,5,220
EPOCHS=(1,3,5,7,10)
MODE="reuse_rotation"
SEEDS=(42,314)
PHASE11_REPORT_SHA="893540da42fac73b43cada2695f0273fbc7deff12aae0a71d1fc0729addd3794"

def parent_plans(expanded):
    old=prior_plans(expanded)
    parent=expanded/"extended-learning-v1"
    r,_,_=parent_inputs(parent)
    rows=read(parent/"reviewed-sources.json")["sources"]
    caches=read(parent/"cache-hashes.json")
    items=[]
    for row in rows:
        stem=Path(row["source"]).stem
        found=[(f,h) for f,h in caches.items() if Path(f).name.startswith(stem+"_") and Path(f).name.endswith("_krea2drv.safetensors")]
        if len(found)!=1: raise ValueError("missing prior latent hash")
        items.append({"source_sha256":row["source_sha256"],"latent_sha256":found[0][1]})
    return [*old,{"items":items}]

def source_policy(old,reuse_development):
    if not reuse_development: return old
    # prior_plans order is pinned: development, Phase7 confirmation,
    # Phase10 confirmation, Phase11, Phase12. Only development may overlap.
    if len(old)!=5 or old[0].get("plan_sha256") is None or len(old[0].get("items",[]))!=32:
        raise ValueError("expected pinned 32-source development plan")
    return old[1:]

def overlap_report(rows,unused,old):
    development={v["source_sha256"] for v in old[0]["items"]}
    return {role:sum(r["role"]==role and r["source_sha256"] in development for r in [*rows,*unused])
            for role in ("train","holdout","unused")}

def select_split(images,old):
    excluded={v["source_sha256"] for p in old for v in p["items"]}
    if not images.is_dir(): raise ValueError("Dataset folder not found: "+str(images))
    candidates=[]; stems=set(); counts={"images":0,"missing_caption":0,"prior_overlap":0,"duplicate_source":0,"empty_or_invalid_caption":0,"stem_collision":0}
    seen=set()
    for p in sorted(images.iterdir(),key=lambda p:(digest(["ferwilder-quality-v1",p.name]),p.name)):
        if not p.is_file() or p.suffix.lower() not in panel.SUFFIXES: continue
        counts["images"]+=1
        if not p.with_suffix(".txt").is_file(): counts["missing_caption"]+=1; continue
        h=sha(p)
        if h in excluded: counts["prior_overlap"]+=1; continue
        if h in seen: counts["duplicate_source"]+=1; continue
        if p.stem.casefold() in stems: counts["stem_collision"]+=1; continue
        try: row=panel.entry(p,"train")
        except (ValueError,UnicodeError): counts["empty_or_invalid_caption"]+=1; continue
        if row["source_sha256"]!=h: raise ValueError("source changed during scan")
        candidates.append(row); seen.add(h); stems.add(p.stem.casefold())
    print(f"[Ferwilder] eligible={len(candidates)}; exclusions={counts}",flush=True)
    if len(candidates)<TRAIN+HOLD+3: raise ValueError(f"Need {TRAIN+HOLD+3} distinct captioned images; only {len(candidates)} eligible. See exclusions above.")
    # Repeated captions in training are legitimate. Reserve three unique captions
    # for sample-only images, avoiding duplicate captions in the training split.
    from collections import Counter
    freq=Counter(panel.normalized(r["prompt"]) for r in candidates)
    unused=[{**r,"role":"unused"} for r in candidates if freq[panel.normalized(r["prompt"])]==1][:3]
    if len(unused)!=3: raise ValueError("Need three distinct sample-only captions not shared with training")
    reserved={r["source_sha256"] for r in unused}
    rows=[]
    for r in candidates:
        if r["source_sha256"] in reserved: continue
        rows.append({**{k:v for k,v in r.items() if k!="prompt"},"role":"holdout" if len(rows)<HOLD else "train"})
        if len(rows)==TRAIN+HOLD: break
    return rows,unused

def prepare_panel(out,rows,unused):
    inv={}
    for role,prefix in (("train","T"),("holdout","H")):
        for i,row in enumerate([r for r in rows if r["role"]==role]):
            inv[f"{prefix}{i+1:02}"]=panel.entry(Path(row["source"]),role)
    inv.update({f"U{i+1:02}":v for i,v in enumerate(unused)})
    first="T01"; second=next((k for k,v in inv.items() if v["role"]=="train" and panel.normalized(v["prompt"])!=panel.normalized(inv[first]["prompt"])),None)
    if second is None: raise ValueError("Need two distinct training sample captions")
    selection={"approved":False,"near_duplicates_reviewed":False,
               "samples":[{"role":"train","id":first},{"role":"train","id":second},
                          *[{"role":"unused","id":f"U{i:02}"} for i in range(1,4)],
                          {"role":"custom","prompt":"A stylized animal character in a colorful city street, expressive illustration."}]}
    panel.make_review(out,inv,selection)
    p=out/"review.html"
    h=p.read_text(encoding="utf-8").replace("<h2>Choose samples</h2>","<h2>Final Ferwilder qualification</h2><p>Review all training, holdout and sample-only references for near duplicates. The seventh prompt is a fixed unrelated still life control.</p><h2>Choose samples</h2>")
    p.write_text(h,encoding="utf-8")
    write(out/"panel-inventory.json",{"sources":inv,"reference_hashes":{k:sha(out/"references"/(k+".jpg")) for k in inv}})
    write(out/"panel-selection.json",selection)

def approved_panel(out,rows,unused):
    inv=read(out/"panel-inventory.json"); sel=read(out/"panel-selection.json"); sources=inv["sources"]
    expected={r["source_sha256"]:r for r in [*rows,*unused]}
    if len(sources)!=TRAIN+HOLD+3 or {r["source_sha256"] for r in sources.values()}!=set(expected): raise ValueError("visual inventory changed")
    for key,row in sources.items():
        r=expected[row["source_sha256"]]
        if any(row[k]!=r[k] for k in ("source","source_sha256","caption_sha256","role")): raise ValueError("visual source identity changed")
        verify(out/"references"/(key+".jpg"),inv["reference_hashes"][key])
        if row!=panel.entry(Path(row["source"]),row["role"]): raise ValueError("source or caption changed")
    prompts=panel.validate_panel(sel,sources)
    prompts["sample7"]=panel.CUSTOM
    if len({panel.normalized(x) for x in prompts.values()})!=7: raise ValueError("custom duplicates fixed control")
    return prompts,sel["samples"]+[{"role":"custom"}]

def bundle(out):
    tmp=out/"final-quality-results.tmp"; target=out/"final-quality-results.zip"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            rel=f.relative_to(out)
            if f.is_file() and f.suffix in (".json",".log",".toml",".png",".html",".jpg") and not {"selected-images","cache","prior-attempts"}&set(rel.parts):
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
    if os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING") is not None: raise ValueError("unset experimental ring override")
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/"final-quality.lock"),timeout=0):
        all_old=parent_plans(a.expanded)
        old=source_policy(all_old,a.reuse_development_sources)
        policy="development-reuse" if a.reuse_development_sources else "fresh-only"
        selection=out/"reviewed-sources.json"
        if not selection.exists():
            if not a.prepare_only: raise ValueError("Run --prepare-only and review the staged subset first")
            rows,unused=select_split(a.images,old)
            write(selection,{"sources":rows,"unused":unused,"protocol":"ferwilder-quality-v1","source_policy":policy,"development_overlap":overlap_report(rows,unused,all_old)})
            prepare_panel(out,rows,unused)
        else:
            frozen=read(selection)
            rows,unused=frozen["sources"],frozen["unused"]
            if frozen["protocol"]!="ferwilder-quality-v1" or frozen.get("source_policy","fresh-only")!=policy: raise ValueError("wrong frozen source policy; use a new output directory")
        if any(Path(r["source"]).parent!=a.images for r in rows): raise ValueError("source folder changed")
        validate_sources(rows,old,train=TRAIN,hold=HOLD)
        excluded={v["source_sha256"] for p in old for v in p["items"]}|{v["source_sha256"] for v in rows}
        if len(unused)!=3 or len({v["source_sha256"] for v in unused})!=3 or any(v["source_sha256"] in excluded or Path(v["source"]).parent!=a.images or v!=panel.entry(Path(v["source"]),"unused") for v in unused): raise ValueError("invalid sample-only inventory")
        overlap=overlap_report(rows,unused,all_old)
        print("[Ferwilder] source policy:",policy,"development overlap:",overlap,flush=True)
        folder=stage_sources(out,rows)
        print("Selected 22 training + 5 held-out originals:",folder,flush=True)
        for r in rows: print(r["role"],Path(r["source"]).name,flush=True)
        prompt_path=out/"panel-selection.json"
        if a.prepare_only:
            if not (out/"review.html").is_file() or not (out/"panel-selection.json").is_file(): raise ValueError("incomplete preparation; use a new output directory")
            print("Review all split references and approve:",out/"review.html",flush=True)
            return 0
        prompts,visual_selection=approved_panel(out,rows,unused)
        prompt_hash=sha(prompt_path)
        inventory_hash=sha(out/"panel-inventory.json")
        if not a.reviewed_fresh_originals: raise ValueError("Review selected originals for near duplicates; then pass --reviewed-fresh-originals")
        rp=out/"final-quality-report.json"
        if a.expected_inputs and json.loads(a.expected_inputs)!={"reviewed-sources.json":sha(selection),"panel-selection.json":prompt_hash,"panel-inventory.json":inventory_hash}: raise ValueError("queued approved selection changed")
        previous=read(rp) if rp.exists() else None
        if previous is not None and not a.continue_completed: raise FileExistsError("Final quality already started; choose Continue verified arms")
        turbo_hash=sha(a.turbo) if a.turbo else None
        if a.preview_mode=="turbo" and not turbo_hash: raise ValueError("Select the Krea 2 Turbo LoRA in Preferences; no silent fallback")
        if a.preview_mode=="raw" and a.turbo: raise ValueError("RAW preview must not load Turbo")
        attempt=None
        if previous is not None:
            for key,want in (("protocol","q4-final-quality-v1"),("source_policy",policy),("selection_sha256",sha(selection)),
                             ("prompt_sha256",prompt_hash),("inventory_sha256",inventory_hash),("limit",LIMIT),
                             ("mode",MODE),("cache_mib",CACHE_MIB),("epochs",10),("train_seed",43),("checkpoint_epochs",list(EPOCHS))):
                if previous.get(key)!=want: raise ValueError("prior run identity changed: "+key)
            attempt=out/"prior-attempts"/uuid.uuid4().hex
            attempt.mkdir(parents=True)
            shutil.copy2(rp,attempt/rp.name)
            for name in ("latents.log","text.log","transfer-input.json","transfer-bf16.json","transfer-bf16.log","visual-input.json","visual","visual-fizgig","preview.log","final-quality-results.zip"):
                p=out/name
                if p.exists(): shutil.move(str(p),str(attempt/name))

        report={"protocol":"q4-final-quality-v1","status":"running","promotion_allowed":False,
                "prior_compression_gate":"failed","numerical_gate":"pending_review","limit":LIMIT,"mode":MODE,"cache_mib":CACHE_MIB,"arms":{},
                "source_review_attested":True,"source_policy":policy,"development_overlap":overlap,"independent_compression_confirmation":False,"selection_sha256":sha(selection),"prompt_sha256":prompt_hash,"epochs":10,"train_seed":43,"checkpoint_epochs":EPOCHS,"inventory_sha256":inventory_hash}
        report.update(preview_mode=a.preview_mode,turbo_sha256=turbo_hash,reused_arms=[])
        if previous is not None:
            for k in ("model_hashes","template","arms"):
                if k in previous: report[k]=previous[k]
        if previous is not None: report["prior_attempt"]=str(attempt)
        start=time.monotonic()
        def save():
            report["seconds"]=time.monotonic()-start; write(rp,report)
        save()
        try:
            print("[Final quality] verifying immutable model files and 224 payloads",flush=True)
            lock,candidate,_=confirm.inputs(a)
            if lock["controls"]["raw"]!=RAW_SHA or lock["controls"]["q4"]!=Q4_SHA or lock["archive_sha256"]!=REFINED_SHA:
                raise ValueError("unexpected model identity")
            fixed={str(a.raw):RAW_SHA,str(a.q4):Q4_SHA,str(candidate):REFINED_SHA,
                   str(a.expanded/"expanded-lock.json"):LOCK_SHA,str(a.vae):sha(a.vae),str(a.te):sha(a.te)}
            if previous is not None and previous.get("model_hashes") not in (None,fixed): raise ValueError("prior model identities changed")
            report["model_hashes"]=fixed
            report["revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
            held=[folder/Path(r["source"]).name for r in rows if r["role"]=="holdout"]
            held_stems={p.stem.casefold() for p in held}
            train_stems={Path(r["source"]).stem.casefold() for r in rows if r["role"]=="train"}
            hp=out/"holdout.json"; hold_bytes=holdout.content(held,[p.name for p in held],"picked","Final Ferwilder fixed holdout").encode()
            hp.write_bytes(hold_bytes)
            cache=out/"cache"; cache.mkdir(exist_ok=True)
            cfg=out/"dataset.toml"
            cfg.write_text('[general]\nresolution = [1024, 1024]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\nholdout_file = '+json.dumps(str(hp))+'\n[[datasets]]\nimage_directory = '+json.dumps(str(folder))+'\ncache_directory = '+json.dumps(str(cache))+'\n',encoding="utf-8")
            for stage,model in (("latents",a.vae),("text",a.te)):
                print("[Final quality] cache "+stage,flush=True)
                rc=stream([sys.executable,"-u",str(ROOT/"src/fizgig/families/cache.py"),"--family","krea2","--stage",stage,
                           "--dataset_config",str(cfg),"--model",str(model),"--batch_size","1","--skip_existing","--holdout_cache"],out/(stage+".log"),ROOT)
                if rc: raise RuntimeError("cache failed: "+stage)
            result=scan(get("krea2"),cfg.read_text(encoding="utf-8"),vae_model=str(a.vae),text_model=str(a.te))
            if result is None or result["checked"]!=TRAIN+HOLD or result["latents"] or result["text"]: raise ValueError("cache provenance preflight failed")
            caches=cache_inventory(cache,rows,old)
            if previous is not None and previous.get("template") is not None:
                if read(out/"cache-hashes.json")!=caches: raise ValueError("prior cache identities changed")
            write(out/"cache-hashes.json",caches)
            template=trainer_args(a,cfg,out,epochs=10,seed=43,hold=HOLD)
            if previous is not None and previous.get("template") not in (None,template): raise ValueError("prior trainer contract changed")
            report["template"]=template; save()
            reference=None; reference_path=None; snapshot_hash=None; snapshot_path=None; adapters={}; checkpoints={e:{} for e in EPOCHS}
            for label in ARMS:
                validate_sources(rows,old,train=TRAIN,hold=HOLD); stage_sources(out,rows)
                for p,h in caches.items(): verify(p,h)
                if hp.read_bytes()!=hold_bytes: raise ValueError("parent holdout changed")
                dest=out/label
                base="int8" if label==ARMS[0] else ex.NAME
                prior=(previous or {}).get("arms",{}).get(label,{})
                reuse=prior.get("status")=="finished" and prior.get("returncode")==0 and all(k in prior for k in ("trace_sha256","snapshot_fingerprint","checkpoint_hashes"))
                if reuse:
                    rec=read(dest/"attempt.json"); rc=0
                    if any(prior.get(k)!=v for k,v in rec.items()): raise ValueError("prior worker report changed: "+label)
                    verify(dest/"combined-trace.json",prior["trace_sha256"])
                    for epoch in EPOCHS: verify(dest/("adapter.safetensors" if epoch==10 else f"adapter-{epoch:06d}.safetensors"),prior["checkpoint_hashes"][str(epoch)])
                    report["reused_arms"].append(label)
                    print("[Final quality] reusing verified completed arm "+label,flush=True)
                else:
                    if dest.exists():
                        if attempt is None: raise FileExistsError(dest)
                        shutil.move(str(dest),str(attempt/label))
                    args=commands(template,dest,hold_bytes,base,"muon_me",26,LIMIT)
                    result=dest/"attempt.json"
                    cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),"--repo",str(ROOT),
                         "--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,"--result",str(result),
                         "--limit",str(LIMIT),"--final-quality"]
                    if base!="int8":
                        path=a.q4 if label==ARMS[1] else candidate
                        cmd+=["--archive",str(path),"--archive-sha",Q4_SHA if label==ARMS[1] else REFINED_SHA,
                              "--speed-mode",MODE,"--cache-mib",str(CACHE_MIB)]
                    if reference_path: cmd+=["--reference",str(reference_path)]
                    report["arms"][label]={"status":"running"}; save()
                    print("[Final quality] "+label,flush=True)
                    rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                    rec=read(result) if result.is_file() else {}
                report["arms"][label]={**(prior if reuse else {}),**rec,"returncode":rc}; save()
                if rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME":
                    raise RuntimeError("arm failed: "+label)
                if rec["raw_sha256"]!=RAW_SHA or rec["archive_sha256"]!=({"native-int8":None,"original-int4":Q4_SHA,"refined-int4":REFINED_SHA}[label]) or rec["speed_mode"]!=(None if base=="int8" else MODE): raise ValueError("runtime identity mismatch")
                if base!="int8" and (rec["packed_projections"]!=224 or rec["packed_bytes"]!=6457393152): raise ValueError("packed inventory mismatch")
                from phase13_capacity import residency
                residency(rec["stream"],26)
                if reference and (rec["optimizer_groups"]!=report["arms"][ARMS[0]]["optimizer_groups"] or rec["stream"]!=report["arms"][ARMS[0]]["stream"] or any(rec[k]!=report["arms"][ARMS[0]][k] for k in ("device_name","torch_version","physical_vram_bytes"))):
                    raise ValueError("optimizer or stream mismatch")
                trace_path=dest/"combined-trace.json"; trace=read(trace_path)
                check_trace(trace,reference,train_stems,held_stems,limit=LIMIT,passes=10)
                if [v['update'] for v in trace['validation']]!=list(range(0,LIMIT,TRAIN)): raise ValueError('missing epoch validation')
                snap_path=dest/".fizgig_val_adapter.pt"; snap=torch.load(snap_path,map_location="cpu",weights_only=True)
                if len(snap["wanted"])!=HOLD or {item_stem(x,held_stems) for x in snap["wanted"]}!=held_stems or set(snap["wanted"])!=set(snap["batches"]) or snap["ts"]!=[.125,.375,.625,.875] or snap["seed"]!=42:
                    raise ValueError("invalid actual held-out snapshot")
                sig=fingerprint(snap)
                if reuse and sig!=prior["snapshot_fingerprint"]: raise ValueError("prior heldout snapshot changed")
                if reference is None:
                    reference=trace; reference_path=trace_path; snapshot_hash=sig; snapshot_path=snap_path
                elif sig!=snapshot_hash: raise ValueError("paired holdout snapshot mismatch")
                adapter=dest/"adapter.safetensors"; verify(adapter,rec["final_sha256"])
                adapters[label]=str(adapter)
                for epoch in EPOCHS:
                    ck=adapter if epoch==10 else dest/f"adapter-{epoch:06d}.safetensors"
                    checkpoints[epoch][label]=str(ck)
                report["arms"][label]["checkpoint_hashes"]={str(epoch):sha(checkpoints[epoch][label]) for epoch in checkpoints}
                report["arms"][label].update(trace_sha256=sha(trace_path),snapshot_fingerprint=sig); save()
            report["transfer"]={}
            # Single BF16 load, one baseline and fifteen saved checkpoints.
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
                score_panel={**transfer,"scores":scores}
                check_transfer(score_panel,group,snapshot_hash,hold=HOLD)
                report["transfer"][str(epoch)]=score_panel
            save()
            # Common BF16 samples, same approved prompts and two fixed seeds.
            verify(prompt_path,prompt_hash); verify(out/"panel-inventory.json",inventory_hash)
            if approved_panel(out,rows,unused)!=(prompts,visual_selection): raise ValueError("panel changed")
            visual_manifest=out/"visual-input.json"
            write(visual_manifest,{"raw":str(a.raw),"raw_sha256":RAW_SHA,"vae":str(a.vae),"vae_sha256":fixed[str(a.vae)],
                 "te":str(a.te),"te_sha256":fixed[str(a.te)],"prompts":prompts,"selection":visual_selection,"seeds":SEEDS,
                 "adapters":adapters,"adapter_sha256":{label:report["arms"][label]["final_sha256"] for label in ARMS}})
            report["status"]="numerical_completed"; save()
            m=read(visual_manifest); m.update(preview_mode=a.preview_mode,turbo=str(a.turbo) if a.turbo else None,turbo_sha256=turbo_hash)
            write(visual_manifest,m)
            visual_out=out/"visual-fizgig"
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("fizgig_quality_visual.py")),"--manifest",str(visual_manifest),"--out",str(visual_out)],out/"preview.log",ROOT)
            if rc: raise RuntimeError("native Fizgig preview failed")
            visual=read(visual_out/"visual-report.json")
            if visual.get("status")!="completed" or len(visual.get("images",{}))!=56: raise ValueError("incomplete visual panel")
            report["visual"]=visual
            for name,h in visual["images"].items(): verify(visual_out/name,h)
            verify(out/"panel-inventory.json",inventory_hash)
            if approved_panel(out,rows,unused)!=(prompts,visual_selection): raise ValueError("panel changed")
            for epoch,group in checkpoints.items():
                for label,path in group.items(): verify(path,report["arms"][label]["checkpoint_hashes"][str(epoch)])
            verify(prompt_path,prompt_hash)
            for p,h in {**fixed,**caches}.items(): verify(p,h)
            if a.turbo: verify(a.turbo,turbo_hash)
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
    p.add_argument("--images",type=Path,required=True)
    for key in ("raw","vae","te"): p.add_argument("--"+key,type=Path)
    p.add_argument("--q4",type=Path,default=ROOT/"output_loras/q4-execution-v2/q4-execution.safetensors")
    p.add_argument("--expanded",type=Path,default=BASE/"q4-expanded-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/final-quality-ferwilder-v1")
    p.add_argument("--expected-inputs",help="JSON map of queued approved source and prompt identities")
    p.add_argument("--continue-completed",action="store_true",help="Reuse verified completed arms only; archive interrupted arm and restart it")
    p.add_argument("--preview-mode",choices=("raw","turbo"),default="raw")
    p.add_argument("--turbo",type=Path)
    p.add_argument("--reuse-development-sources",action="store_true",help="Allow overlap only with pinned compression development sources; no independent qualification claim")
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only",action="store_true")
    modes.add_argument("--reviewed-fresh-originals",action="store_true")
    a=p.parse_args()
    a.expanded=a.expanded.resolve()
    if a.turbo: a.turbo=a.turbo.resolve()
    from phase13_capacity import PARENT_SHA
    from fit_queue import arg
    parent=a.expanded/"extended-learning-v1/phase12-report.json"
    verify(parent,PARENT_SHA)
    template=read(parent)["template"]
    for key,flag in (("raw","--dit"),("vae","--vae"),("te","--text_encoder")):
        if getattr(a,key) is None: setattr(a,key,Path(arg(template,flag)))
    for key in ("raw","images","vae","te","q4","expanded","out"): setattr(a,key,getattr(a,key).resolve())
    if a.out==a.expanded or a.out in a.expanded.parents or any(a.out==a.expanded/n or a.expanded/n in a.out.parents for n in ("archive","confirmation-v1","extended-learning-v1","portable-lora-v1","caption-panel-v1")): p.error("output must not overwrite prior experiment")
    if a.out==a.images or a.images in a.out.parents: p.error("output must be outside input image folder")
    return run(a)

if __name__=="__main__":
    sys.exit(main())
