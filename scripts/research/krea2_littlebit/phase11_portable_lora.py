"""Phase 11: immutable three-arm, 32-update portable LoRA experiment."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"output_loras/littlebit_comparisons"
RAW_SHA="f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7"
Q4_SHA="0be68c95bc2d1c89cc4ead92189dd62d2111f44c08cc6900bb14cde187b3164f"
LOCK_SHA="f92b42e76462faa8bb080a410dad5883d1ebbd18bdc6bd97bc4621c8efd4ae97"
REFINED_SHA="80364891a77bb0f0b8b2bf563eeedbf333644bbe0036df6349a3dee4054df251"
PHASE10_PLAN="8d01dc4ad85d25f58e0d92a71e2f68fff558b46d82e1febd274e66d21db100a8"
ARMS=("native-int8","original-int4","refined-int4")
TRAIN,HOLD,LIMIT=16,4,32
MODE="reuse"
CACHE_MIB=256
SUFFIXES={".png",".jpg",".jpeg",".webp",".bmp"}

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def write(p,v):
    p=Path(p); t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(v,indent=2),encoding="utf-8"); os.replace(t,p)

def verify(p,h):
    if sha(p)!=h: raise ValueError("identity changed: "+str(p))

def select_sources(folder,excluded,*,train=TRAIN,hold=HOLD,domain="phase11-v1"):
    seen=set(excluded); stems=set(); rows=[]
    for p in sorted(Path(folder).iterdir(),key=lambda x:(digest([domain,x.name]),x.name)):
        cap=p.with_suffix(".txt")
        if not p.is_file() or p.suffix.lower() not in SUFFIXES or not cap.is_file() or p.stem.casefold() in stems: continue
        h=sha(p)
        if h in seen: continue
        seen.add(h); stems.add(p.stem.casefold())
        rows.append({"source":str(p.resolve()),"source_sha256":h,"caption_sha256":sha(cap),
                     "role":"holdout" if len(rows)<hold else "train"})
        if len(rows)==train+hold: break
    if len(rows)!=train+hold: raise ValueError(f"Need {train+hold} distinct fresh captioned originals, found {len(rows)}")
    return rows

def validate_sources(rows,old,*,train=TRAIN,hold=HOLD):
    if len(rows)!=train+hold or sum(r["role"]=="holdout" for r in rows)!=hold or sum(r["role"]=="train" for r in rows)!=train:
        raise ValueError("wrong source split")
    for k in ("source_sha256",):
        values=[r[k] for r in rows]
        if len(set(values))!=len(values) or set(values)&{r[k] for p in old for r in p["items"]}:
            raise ValueError("source overlap")
    if len({Path(r["source"]).stem.casefold() for r in rows})!=len(rows): raise ValueError("cache stem collision")
    for r in rows:
        p=Path(r["source"]); verify(p,r["source_sha256"]); verify(p.with_suffix(".txt"),r["caption_sha256"])

def parent_plans(expanded):
    import fixed_refit_q4_confirm as confirm
    import fixed_refit_bank as bank
    old=confirm.parents()
    p=bank.load_plan(expanded/"confirmation-v1/capture-plan.json",confirm.keys())
    if p["plan_sha256"]!=PHASE10_PLAN or p["confirmation_lock_sha256"]!=LOCK_SHA or p["raw_sha256"]!=RAW_SHA:
        raise ValueError("Phase 10 plan identity mismatch")
    return [*old,p]

def stage_sources(out,rows):
    folder=out/"selected-images"; folder.mkdir(exist_ok=True)
    expected=set()
    for row in rows:
        p=Path(row["source"])
        for src,key in ((p,"source_sha256"),(p.with_suffix(".txt"),"caption_sha256")):
            dst=folder/src.name; expected.add(dst.name)
            if not dst.exists():
                tmp=dst.with_suffix(dst.suffix+".partial")
                shutil.copyfile(src,tmp); verify(tmp,row[key]); os.replace(tmp,dst)
            verify(dst,row[key])
    if {p.name for p in folder.iterdir()}!=expected: raise ValueError("unexpected staged files")
    return folder

def cache_inventory(cache,rows,old):
    seen=set(); prior={r["latent_sha256"] for p in old for r in p["items"]}
    files={}
    for r in rows:
        stem=Path(r["source"]).stem
        folder=cache/("_fizgig_holdout" if r["role"]=="holdout" else "")
        pattern=re.compile(re.escape(stem)+r"_\d+x\d+_krea2drv\.safetensors$")
        latent=[p for p in folder.iterdir() if p.is_file() and pattern.fullmatch(p.name)]
        text=folder/(stem+"_krea2drv_te.safetensors")
        if len(latent)!=1 or not text.is_file(): raise ValueError("missing/ambiguous cache for "+stem)
        for path in (latent[0],text):
            files[str(path)]=sha(path)
        h=files[str(latent[0])]
        if h in seen or h in prior: raise ValueError("latent overlap: "+stem)
        seen.add(h)
    actual={str(p) for p in cache.rglob("*.safetensors")}
    if actual!=set(files): raise ValueError("unexpected cache inventory")
    return files

def item_stem(key,stems):
    name=Path(str(key)).name.casefold()
    return name if name in stems else Path(name).stem

def check_trace(trace,reference,train_stems,hold_stems,*,limit=LIMIT,passes=2):
    steps=trace["steps"]
    if trace["completed_updates"]!=limit or len(steps)!=limit or len(set(trace["modules"]))!=224:
        raise ValueError("incomplete trace")
    first=trace.get("first_update")
    if not trace.get("initial_sha256") or not first or not 1<=first["step"]<=limit or set(first["modules"])!=set(trace["modules"]):
        raise ValueError("missing first update diagnostic")
    if not any(v["frobenius"]>0 for v in first["modules"].values()) or any(not math.isfinite(v["frobenius"]) or v["frobenius"]<0 or len(v["coordinates"])!=4 or any(len(x)!=4 or not all(math.isfinite(y) for y in x) for x in v["coordinates"]) for v in first["modules"].values()):
        raise ValueError("invalid first update diagnostic")
    counts={s:0 for s in train_stems}
    for i,r in enumerate(steps):
        if r["step"]!=i+1 or len(r["items"])!=1 or not r.get("input_sha256") or not all(math.isfinite(r[k]) for k in ("loss","timestep","seconds")) or r["seconds"]<=0:
            raise ValueError("invalid step")
        if not 0<=r["timestep"]<=1 or not 800000<=r["pixels"]<=1200000 or r["tokens"]<=0 or r["tokens"]%256:
            raise ValueError("unexpected realized shape/timestep")
        stem=item_stem(r["items"][0],train_stems|hold_stems)
        if stem not in counts or stem in hold_stems: raise ValueError("unexpected training item "+stem)
        counts[stem]+=1
        if reference:
            b=reference["steps"][i]
            if any(r[k]!=b[k] for k in ("input_sha256","items","timestep","pixels","tokens")):
                raise ValueError("realized input mismatch at "+str(i+1))
    if set(counts.values())!={passes}: raise ValueError("unexpected number of passes through training images")
    if reference and any(trace[k]!=reference[k] for k in ("initial_sha256","modules")):
        raise ValueError("initial adapter mismatch")
    if not trace["validation"]: raise ValueError("missing on-base validation")

def check_transfer(row,adapters,snapshot_hash,*,hold=HOLD):
    if row["status"]!="finished" or row["precision"]!="bf16" or row["snapshot_fingerprint"]!=snapshot_hash or row["raw_sha256"]!=RAW_SHA:
        raise ValueError("invalid transfer identity")
    scores=row["scores"]
    if set(scores)!={"no_adapter",*ARMS}: raise ValueError("missing transfer arm")
    for name,v in scores.items():
        if not math.isfinite(v["loss"]) or len(v["per_timestep"])!=4 or len(v["per_image"])!=hold or set(v["per_image"])!=set(row["holdout"]):
            raise ValueError("invalid holdout score")
        if not all(len(x)==4 and all(math.isfinite(y) for y in x) for x in v["per_image"].values()) or not all(math.isfinite(x) for x in v["per_timestep"]):
            raise ValueError("invalid per-image/timestep score")
        if name in adapters and v["adapter_sha256"]!=sha(adapters[name]): raise ValueError("adapter identity mismatch")

def bundle(out):
    tmp=out/"phase11-results.tmp"; target=out/"phase11-results.zip"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in (".json",".log",".toml",".png") and "selected-images" not in p.relative_to(out).parts and "cache" not in p.relative_to(out).parts:
                z.write(p,p.relative_to(out).as_posix())
    os.replace(tmp,target)
    return target

def trainer_args(a,cfg,out,*,epochs=2,seed=42,hold=HOLD):
    from combined_worker import OPT_ARGS
    return ["--family","krea2","--dit",str(a.raw),"--dataset_config",str(cfg),
            "--output_dir",str(out),"--output_name","adapter","--precision","int8",
            "--network_type","lora","--network_dim","32","--network_alpha","32",
            "--optimizer_type","muon_me","--optimizer_args",OPT_ARGS+" chunk_memory_mib=128",
            "--learning_rate","0.00045","--ema_decay","0.98","--seed",str(seed),
            "--max_train_epochs",str(epochs),"--blocks_to_swap","26","--gradient_accumulation_steps","1",
            "--gradient_checkpointing","on","--compile_blocks","off","--lr_scheduler","constant",
            "--family_option","training_method=global_replay","--send_only_force","--send_only_swap",
            "--no-auto_reclaim_vram","--no-background_loading","--validation_loss",
            "--validation_images",str(hold),"--validation_timesteps","4","--validation_seed","42",
            "--validation_groups","1","--validation_every_steps","0",
            "--vae",str(a.vae),"--text_encoder",str(a.te)]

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
    with FileLock(str(out/"phase11.lock"),timeout=0):
        old=parent_plans(a.expanded)
        selection=out/"reviewed-sources.json"
        if not selection.exists():
            if not a.prepare_only: raise ValueError("Run --prepare-only and review the staged subset first")
            rows=select_sources(a.images,{v["source_sha256"] for p in old for v in p["items"]})
            write(selection,{"sources":rows,"protocol":"phase11-source-v1"})
        else:
            rows=read(selection)["sources"]
        if any(Path(r["source"]).parent!=a.images for r in rows): raise ValueError("source folder changed")
        validate_sources(rows,old)
        folder=stage_sources(out,rows)
        print("Selected 16 training + 4 held-out originals:",folder,flush=True)
        for r in rows: print(r["role"],Path(r["source"]).name,flush=True)
        if a.prepare_only: return 0
        if not a.reviewed_fresh_originals: raise ValueError("Review selected originals for near duplicates; then pass --reviewed-fresh-originals")
        rp=out/"phase11-report.json"
        if rp.exists(): raise FileExistsError("Phase 11 already started; use a new explicit output for a separately declared run")
        report={"protocol":"q4-portable-lora-v1","status":"running","promotion_allowed":False,
                "numerical_gate":"failed","limit":LIMIT,"mode":MODE,"cache_mib":CACHE_MIB,"arms":{},
                "source_review_attested":True,"selection_sha256":sha(selection)}
        start=time.monotonic()
        def save():
            report["seconds"]=time.monotonic()-start; write(rp,report)
        save()
        try:
            print("[Phase 11] verifying immutable model files and 224 payloads",flush=True)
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
            hp=out/"holdout.json"; hold_bytes=holdout.content(held,[p.name for p in held],"picked","Phase 11 fixed holdout").encode()
            hp.write_bytes(hold_bytes)
            cache=out/"cache"; cache.mkdir(exist_ok=True)
            cfg=out/"dataset.toml"
            cfg.write_text('[general]\nresolution = [1024, 1024]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\nholdout_file = '+json.dumps(str(hp))+'\n[[datasets]]\nimage_directory = '+json.dumps(str(folder))+'\ncache_directory = '+json.dumps(str(cache))+'\n',encoding="utf-8")
            for stage,model in (("latents",a.vae),("text",a.te)):
                print("[Phase 11] cache "+stage,flush=True)
                rc=stream([sys.executable,"-u",str(ROOT/"src/fizgig/families/cache.py"),"--family","krea2","--stage",stage,
                           "--dataset_config",str(cfg),"--model",str(model),"--batch_size","1","--skip_existing","--holdout_cache"],out/(stage+".log"),ROOT)
                if rc: raise RuntimeError("cache failed: "+stage)
            result=scan(get("krea2"),cfg.read_text(encoding="utf-8"),vae_model=str(a.vae),text_model=str(a.te))
            if result is None or result["checked"]!=TRAIN+HOLD or result["latents"] or result["text"]: raise ValueError("cache provenance preflight failed")
            caches=cache_inventory(cache,rows,old); write(out/"cache-hashes.json",caches)
            template=trainer_args(a,cfg,out)
            report["template"]=template; save()
            reference=None; reference_path=None; snapshot_hash=None; snapshot_path=None; adapters={}
            for label in ARMS:
                validate_sources(rows,old); stage_sources(out,rows)
                for p,h in caches.items(): verify(p,h)
                if hp.read_bytes()!=hold_bytes: raise ValueError("parent holdout changed")
                dest=out/label
                base="int8" if label==ARMS[0] else ex.NAME
                args=commands(template,dest,hold_bytes,base,"muon_me",26,LIMIT)
                result=dest/"attempt.json"
                cmd=[sys.executable,"-u",str(Path(__file__).with_name("combined_worker.py")),"--repo",str(ROOT),
                     "--base",base,"--optimizer","muon_me","--raw-sha",RAW_SHA,"--result",str(result),
                     "--limit",str(LIMIT),"--phase11"]
                if base!="int8":
                    path=a.q4 if label==ARMS[1] else candidate
                    cmd+=["--archive",str(path),"--archive-sha",Q4_SHA if label==ARMS[1] else REFINED_SHA,
                          "--speed-mode",MODE,"--cache-mib",str(CACHE_MIB)]
                if reference_path: cmd+=["--reference",str(reference_path)]
                report["arms"][label]={"status":"running"}; save()
                print("[Phase 11] "+label,flush=True)
                rc=stream([*cmd,"--",*args],dest/"run.log",ROOT)
                rec=read(result) if result.is_file() else {}
                report["arms"][label]={**rec,"returncode":rc}; save()
                if rc or rec.get("status")!="finished" or rec.get("completed_updates")!=LIMIT or rec.get("optimizer_class")!="MuonME":
                    raise RuntimeError("arm failed: "+label)
                if reference and (rec["optimizer_groups"]!=report["arms"][ARMS[0]]["optimizer_groups"] or rec["stream"]!=report["arms"][ARMS[0]]["stream"]):
                    raise ValueError("optimizer or stream mismatch")
                trace_path=dest/"combined-trace.json"; trace=read(trace_path)
                check_trace(trace,reference,train_stems,held_stems)
                snap_path=dest/".fizgig_val_adapter.pt"; snap=torch.load(snap_path,map_location="cpu",weights_only=True)
                if len(snap["wanted"])!=HOLD or {item_stem(x,held_stems) for x in snap["wanted"]}!=held_stems or set(snap["wanted"])!=set(snap["batches"]) or snap["ts"]!=[.125,.375,.625,.875] or snap["seed"]!=42:
                    raise ValueError("invalid actual held-out snapshot")
                sig=fingerprint(snap)
                if reference is None:
                    reference=trace; reference_path=trace_path; snapshot_hash=sig; snapshot_path=snap_path
                elif sig!=snapshot_hash: raise ValueError("paired holdout snapshot mismatch")
                adapter=dest/"adapter.safetensors"; verify(adapter,rec["final_sha256"])
                adapters[label]=str(adapter)
                report["arms"][label].update(trace_sha256=sha(trace_path),snapshot_fingerprint=sig); save()
            manifest=out/"transfer-input.json"
            write(manifest,{"raw":str(a.raw),"raw_sha256":RAW_SHA,"snapshot":str(snapshot_path),
                            "snapshot_fingerprint":snapshot_hash,"adapters":adapters,"preview":True})
            result=out/"transfer-bf16.json"
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("combined_transfer.py")),"--repo",str(ROOT),
                       "--manifest",str(manifest),"--precision","bf16","--out",str(result)],out/"transfer-bf16.log",ROOT)
            if rc: raise RuntimeError("common BF16 transfer failed")
            transfer=read(result); check_transfer(transfer,adapters,snapshot_hash)
            report["transfer"]=transfer
            verify(out/"phase11-preview-latents.pt",transfer["preview_latents_sha256"])
            save()
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("phase11_preview_decode.py")),"--vae",str(a.vae),
                       "--input",str(out/"phase11-preview-latents.pt"),"--out",str(out/"previews")],out/"preview-decode.log",ROOT)
            if rc: raise RuntimeError("preview decode failed")
            preview_files={p.stem:sha(p) for p in (out/"previews").glob("*.png")}
            if set(preview_files)!={"no_adapter",*ARMS}: raise ValueError("missing preview output")
            report["preview_hashes"]=preview_files
            for name,path in adapters.items(): verify(path,transfer["scores"][name]["adapter_sha256"])
            for p,h in {**fixed,**caches}.items(): verify(p,h)
            validate_sources(rows,old); stage_sources(out,rows)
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
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/portable-lora-v1")
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only",action="store_true")
    modes.add_argument("--reviewed-fresh-originals",action="store_true")
    a=p.parse_args()
    for key in ("raw","images","vae","te","q4","expanded","out"): setattr(a,key,getattr(a,key).resolve())
    if a.out==a.images or a.images in a.out.parents: p.error("output must be outside input image folder")
    return run(a)

if __name__=="__main__":
    sys.exit(main())
