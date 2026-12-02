"""Phase 10: independently confirm the immutable full Q4 archive. No fitting."""
import argparse
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zipfile

import torch
from filelock import FileLock
from safetensors import safe_open
import fixed_refit_bank as bank
import fixed_refit_screen as screen
import fixed_format_refit as refit
import fixed_refit_q4_expand as expand
import fixed_refit_q4_runtime as prior
import fixed_refit_queue as queue
import native_codec as nc
from fit_queue import atomic_json

ROOT=expand.ROOT
BASE=expand.BASE
LOCK_SHA="f92b42e76462faa8bb080a410dad5883d1ebbd18bdc6bd97bc4621c8efd4ae97"
ARCHIVE_SHA="80364891a77bb0f0b8b2bf563eeedbf333644bbe0036df6349a3dee4054df251"
PROTOCOL="q4-expanded-confirmation-v1"
COUNT=16
PAYLOAD_BYTES=6457393152

def keys():
    return tuple(sorted(nc.ELIGIBLE))

def disjoint(items,parents,fields=("source_sha256","latent_sha256")):
    for field in fields:
        seen={v[field] for p in parents for v in p["items"]}
        new=[v[field] for v in items]
        if len(new)!=COUNT or len(set(new))!=COUNT or seen.intersection(new):
            raise ValueError("fresh confirmation overlap or duplicate: "+field)

def parents():
    dev=BASE/"littlebit-20261201-061313-4692c3/compression-accuracy/capture-plan.json"
    expand.check_file(dev,prior.DEV_SHA)
    matches=[p for p in BASE.glob("*/compression-accuracy/capture-plan.json") if bank.sha(p)==prior.PLAN_SHA]
    if not matches: raise ValueError("pinned Phase 7 confirmation plan missing")
    return [bank.load_plan(dev),bank.load_plan(matches[0])]

def inputs(a):
    lp=a.expanded/"expanded-lock.json"
    expand.check_file(lp,LOCK_SHA)
    lock=expand.read(lp)
    if (lock["status"]!="locked" or lock["protocol"]!=expand.PROTOCOL
        or lock["promotion_allowed"] is not False or lock["archive_sha256"]!=ARCHIVE_SHA
        or lock["payload_bytes"]!=PAYLOAD_BYTES or set(lock["inventory"])!=set(keys())
        or lock["parent_lock_sha256"]!=prior.LOCK_SHA
        or lock["runtime_report_sha256"]!=expand.RUNTIME_SHA):
        raise ValueError("unexpected expanded candidate lock")
    candidate=a.expanded/lock["archive"]
    if candidate.resolve().parent.parent!=(a.expanded/"archive").resolve():
        raise ValueError("unsafe archive path")
    expand.check_file(candidate,ARCHIVE_SHA)
    if candidate.stat().st_size!=lock["file_bytes"]: raise ValueError("candidate file size changed")
    for path,kind in ((a.raw,"raw"),(a.q4,"q4")): expand.check_file(path,lock["controls"][kind])
    with safe_open(str(a.q4),framework="pt",device="cpu") as f, safe_open(str(candidate),framework="pt",device="cpu") as g:
        specs=screen.check_archive(f,lock["controls"]["raw"],"q4")
        if screen.check_archive(g,lock["controls"]["raw"],"q4")!=specs:
            raise ValueError("candidate execution schema changed")
        expected={**f.metadata(),"refinement_parent_archive_sha256":lock["controls"]["q4"],
                  "refinement_identity":lock["identity"],"refinement_scope":expand.PROTOCOL}
        if g.metadata()!=expected: raise ValueError("candidate provenance mismatch")
        total=0
        for key in keys():
            p=g.get_tensor(key); old=f.get_tensor(key); row=lock["inventory"][key]
            if (p.shape!=old.shape or p.dtype!=old.dtype or p.nbytes!=row["bytes"]
                or hashlib.sha256(p.numpy().tobytes()).hexdigest()!=row["payload_sha256"]
                or row["chosen"] not in ("control","scale_only","scale_code","preserved_scale_code")
                or (row["chosen"]=="control" and not torch.equal(p,old))):
                raise ValueError("candidate payload mismatch: "+key)
            total+=p.nbytes
        if total!=PAYLOAD_BYTES: raise ValueError("candidate payload total changed")
    return lock,candidate,specs

def choose_sources(photos,old):
    """Bound the test, not the user's dataset; skip exact repeats."""
    seen={v["source_sha256"] for p in old for v in p["items"]}
    stems=set(); rows=[]
    for p in sorted(photos,key=lambda p:(hashlib.sha256(("qh-refit-ui-v1:"+p.name).encode()).digest(),p.name)):
        caption=p.with_suffix(".txt")
        if not caption.is_file() or p.stem.casefold() in stems: continue
        digest=bank.sha(p)
        if digest in seen: continue
        seen.add(digest); stems.add(p.stem.casefold())
        rows.append({"source":str(p),"source_sha256":digest,"caption_sha256":bank.sha(caption)})
        if len(rows)==COUNT: break
    if len(rows)!=COUNT:
        raise ValueError(f"Need at least {COUNT} distinct fresh captioned images; found {len(rows)} eligible")
    return {"source_clusters_reviewed":True,"sources":rows}

def snapshot(a,old,out):
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.dataset.image_dataset import glob_images
    frozen=out/"reviewed-sources.json"
    if frozen.exists():
        snap=expand.read(frozen)
        if snap.get("source_clusters_reviewed") is not True: raise ValueError("missing source review")
    else:
        photos=[Path(p).resolve() for p in glob_images(str(a.images),caption_extension=".txt")]
        snap=choose_sources([p for p in photos if p.parent==a.images],old)
    disjoint(snap["sources"],old,("source_sha256",))
    for row in snap["sources"]:
        p=Path(row["source"])
        if p.resolve().parent!=a.images: raise ValueError("frozen source folder changed")
        expand.check_file(p,row["source_sha256"])
        expand.check_file(p.with_suffix(".txt"),row["caption_sha256"])
    return snap

def stage_sources(out,snap):
    """Copy only selected images; native cache stage sees only this subset."""
    from fizgig.web.fixed_refit_plan import source_snapshot
    folder=out/"selected-images"; folder.mkdir(exist_ok=True)
    expected=set()
    for row in snap["sources"]:
        src=Path(row["source"])
        for p,digest in ((src,row["source_sha256"]),(src.with_suffix(".txt"),row["caption_sha256"])):
            dest=folder/p.name; expected.add(dest.name)
            if not dest.exists():
                tmp=dest.with_name(dest.name+".partial")
                shutil.copyfile(p,tmp)
                expand.check_file(tmp,digest)
                os.replace(tmp,dest)
            expand.check_file(dest,digest)
    if {p.name for p in folder.iterdir()}!=expected:
        raise ValueError("unexpected staged subset files")
    rows=source_snapshot(folder,COUNT)
    if {(x["source_sha256"],x["caption_sha256"]) for x in rows}!={(x["source_sha256"],x["caption_sha256"]) for x in snap["sources"]}:
        raise ValueError("staged subset mismatch")
    return folder,{"source_clusters_reviewed":True,"sources":rows}

def make_config(folder,out):
    # Same 1 MP bucket regime as the original research queue.
    return ('[general]\nresolution = [1024, 1024]\ncaption_extension = ".txt"\n'
            'batch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\n'
            '[[datasets]]\nimage_directory = '+json.dumps(str(folder))+
            '\ncache_directory = '+json.dumps(str(out/"cache"))+'\n')

def make_plan(a,out,old,snap):
    folder,staged=stage_sources(out,snap)
    expand.ensure_json(out/"staged-sources.json",staged)
    path=out/"capture-plan.json"
    if path.exists():
        plan=bank.load_plan(path,keys())
        if plan.get("confirmation_lock_sha256")!=LOCK_SHA: raise ValueError("wrong confirmation lock")
        if {(x["source_sha256"],x["caption_sha256"]) for x in plan["items"]}!={(x["source_sha256"],x["caption_sha256"]) for x in snap["sources"]}:
            raise ValueError("frozen source snapshot changed")
        disjoint(plan["items"],old)
        return plan
    cfg=out/"dataset.toml"
    text=make_config(folder,out)
    if cfg.exists() and cfg.read_text(encoding="utf-8")!=text: raise ValueError("dataset config changed")
    cfg.write_text(text,encoding="utf-8")
    (out/"cache").mkdir(exist_ok=True)
    for stage,model in (("latents",a.vae),("text",a.te)):
        print("[Q4 confirmation] cache "+stage,flush=True)
        cmd=[sys.executable,"-u",str(ROOT/"src/fizgig/families/cache.py"),"--family","krea2",
             "--stage",stage,"--dataset_config",str(cfg),"--model",str(model),"--skip_existing","--batch_size","1"]
        if queue.stream(cmd,out/(stage+".log"),ROOT): raise RuntimeError("native cache stage failed: "+stage)
    m=queue.manifest(SimpleNamespace(repo=ROOT,raw=a.raw,snapshot=out/"staged-sources.json",
                  dataset=cfg,vae=a.vae,te=a.te,out=out,confirm_parent=True))
    draft=out/"capture-plan-draft.json"
    if draft.exists():
        plan=bank.load_plan(draft)
    else:
        plan=bank.freeze_plan(m,a.raw,draft,confirmation_lock=LOCK_SHA)
    disjoint(plan["items"],old)
    if {(x["source_sha256"],x["caption_sha256"]) for x in plan["items"]}!={(x["source_sha256"],x["caption_sha256"]) for x in snap["sources"]}:
        raise ValueError("draft source snapshot changed")
    plan.pop("plan_sha256"); plan["keys"]=list(keys()); plan["plan_sha256"]=bank.digest(plan)
    atomic_json(path,plan)
    return bank.load_plan(path,keys())

def capture(a,out,plan,specs):
    marker=out/"confirmation-bank.json"
    parent=out/"captures"
    if marker.exists():
        info=expand.read(marker); folder=out/info["folder"]
        if folder.resolve().parent.parent!=parent.resolve(): raise ValueError("unsafe bank path")
        expand.check_file(folder/"bank.json",info["sha256"])
    else:
        estimate=COUNT*len(bank.TIMESTEPS)*sum(32*sum(s["shape"])+1024 for s in specs.values())
        expand.disk_guard(out,estimate)
        attempt=expand.next_attempt(parent); folder=attempt/"bank"
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--capture-worker",
             "--raw",str(a.raw),"--worker-plan",str(out/"capture-plan.json"),"--worker-out",str(folder)]
        if queue.stream(cmd,attempt/"capture.log",ROOT): raise RuntimeError("teacher capture failed")
        screen.read_bank(folder,plan,"confirmation")
        atomic_json(marker,{"folder":str(folder.relative_to(out)),"sha256":bank.sha(folder/"bank.json")})
    return folder,screen.read_bank(folder,plan,"confirmation")

def score(raw,original,candidate,spec,key,folder,captured,clusters):
    z=screen.teacher(raw,key,spec)
    pan=screen.panels(folder,captured,key,z)
    def evaluate(p):
        q,s,high=refit.unpack_payload(p,spec)
        if not torch.equal(refit.pack_payload(p,spec,q,s,high),p):
            raise ValueError("illegal or changed execution payload")
        return screen.stats(z,refit.decode(q,s,high),pan,clusters)
    control=evaluate(original)
    refined=control if torch.equal(original,candidate) else evaluate(candidate)
    return {"control":control,"candidate":refined}

def read_record(path,identity,key):
    row=expand.read(path); digest=row.pop("record_sha256")
    if bank.digest(row)!=digest or row["identity"]!=identity or row["key"]!=key:
        raise ValueError("confirmation checkpoint identity mismatch")
    return row

def bundle(out):
    tmp=out/"confirmation-results.tmp"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in (".json",".log",".toml"):
                z.write(p,p.relative_to(out).as_posix())
    os.replace(tmp,out/"confirmation-results.zip")

def run(a):
    out=a.expanded/"confirmation-v1"; out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/".run.lock"),timeout=0):
        rp=out/"confirmation-report.json"
        if rp.exists() and expand.read(rp).get("status")=="completed":
            raise ValueError("confirmation already complete; do not repeat adaptively")
        start=time.monotonic()
        report={"status":"running","protocol":PROTOCOL,"promotion_allowed":False,"completed":0,
                "lock_sha256":LOCK_SHA,"archive_sha256":ARCHIVE_SHA}
        try:
            old=parents(); snap=snapshot(a,old,out)
            print(f"[Q4 confirmation] {COUNT} fresh images selected; verifying frozen model archives",flush=True)
            lock,candidate,specs=inputs(a)
            # Freeze source choice and executable recipe before capture or scoring.
            expand.ensure_json(out/"reviewed-sources.json",snap)
            sources={p:bank.sha(Path(__file__).with_name(p)) for p in
                     ("fixed_refit_q4_confirm.py","fixed_refit_bank.py","fixed_refit_screen.py",
                      "fixed_format_refit.py","fixed_refit_q4_expand.py","q4_execution.py","geometry_codec.py","native_codec.py")}
            recipe={"lock":LOCK_SHA,"archive":ARCHIVE_SHA,"snapshot":bank.digest(snap),
                    "images":str(a.images),"vae_sha256":bank.sha(a.vae),"te_sha256":bank.sha(a.te),
                    "threads":a.threads,"torch":str(torch.__version__),"sources":sources,
                    "criteria":"J gain >=5%, paired 95% lower bound >0, existing component gate; no refit"}
            expand.ensure_json(out/"recipe.json",recipe)
            plan=make_plan(a,out,old,snap)
            if plan["raw_sha256"]!=lock["controls"]["raw"]: raise ValueError("teacher identity changed")
            folder,captured=capture(a,out,plan,specs)
            identity=bank.digest({"recipe":recipe,"plan":plan["plan_sha256"],"bank":bank.sha(folder/"bank.json")})
            report.update(identity=identity,plan_sha256=plan["plan_sha256"],bank_sha256=bank.sha(folder/"bank.json"),total=len(keys()))
            rows=[]; dest=out/"projections"; dest.mkdir(exist_ok=True)
            with safe_open(str(a.raw),framework="pt",device="cpu") as raw, safe_open(str(a.q4),framework="pt",device="cpu") as f, safe_open(str(candidate),framework="pt",device="cpu") as g:
                for i,key in enumerate(keys(),1):
                    print(f"[Q4 confirmation] {i}/{len(keys())} {key}",flush=True)
                    p=dest/(key+".json")
                    if p.exists(): row=read_record(p,identity,key)
                    else:
                        m,n=specs[key]["shape"]
                        screen.check_workspace(m,n,len(captured["records"])*16,32*2**30)
                        st=time.monotonic()
                        row={"key":key,"identity":identity,**score(raw,f.get_tensor(key),g.get_tensor(key),specs[key],key,folder,captured,plan["splits"]["confirmation"])}
                        row["seconds"]=time.monotonic()-st
                        atomic_json(p,{**row,"record_sha256":bank.digest(row)})
                    rows.append(row); report["completed"]=i; atomic_json(rp,report); gc.collect()
            result=screen.compare([x["control"] for x in rows],[x["candidate"] for x in rows],bootstrap=True,keys=keys())
            for path,expected in ((a.raw,lock["controls"]["raw"]),(a.q4,lock["controls"]["q4"]),(candidate,ARCHIVE_SHA),(a.expanded/"expanded-lock.json",LOCK_SHA)):
                expand.check_file(path,expected)
            report.update(status="completed",qualified=result["numerical_pass"],comparison=result,
                          scope="224 local projection actions on fresh raw BF16 teacher panels; not end-to-end quality or runtime")
        except BaseException as exc:
            report.update(status="error",error=str(exc)); raise
        finally:
            report["invocation_seconds"]=time.monotonic()-start
            atomic_json(rp,report); bundle(out)
            print("Results:",out/"confirmation-results.zip",flush=True)
        return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--q4",type=Path,default=ROOT/"output_loras/q4-execution-v2/q4-execution.safetensors")
    p.add_argument("--expanded",type=Path,default=BASE/"q4-expanded-v1")
    for key in ("images","vae","te","worker-plan","worker-out"): p.add_argument("--"+key,type=Path)
    p.add_argument("--reviewed-fresh-originals",action="store_true")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--capture-worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path): setattr(a,k,v.resolve())
    if a.threads<1: p.error("positive thread count required")
    torch.set_num_threads(a.threads)
    os.environ["PYTHONPATH"]=str(ROOT/"src")+os.pathsep+os.environ.get("PYTHONPATH","")
    if a.capture_worker:
        bank.capture(ROOT,a.raw,a.worker_plan,"confirmation",a.worker_out,swaps=26,keys=keys()); return
    if not (a.images and a.images.is_dir() and a.vae and a.vae.is_file() and a.te and a.te.is_file() and a.reviewed_fresh_originals):
        p.error("provide --images, --vae, --te and --reviewed-fresh-originals after checking near duplicates against both earlier datasets")
    run(a)

if __name__=="__main__": main()
