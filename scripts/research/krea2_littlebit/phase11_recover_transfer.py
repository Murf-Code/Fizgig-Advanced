"""Recover Phase 11 transfer only from three finished immutable training arms."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import phase11_portable_lora as p

def evidence(out,vae):
    import torch
    from research_trace import fingerprint
    original=p.read(out/"phase11-report.json")
    if (original.get("protocol")!="q4-portable-lora-v1" or original.get("status")!="error"
        or original.get("error")!="common BF16 transfer failed"
        or original.get("promotion_allowed") is not False or original.get("numerical_gate")!="failed"
        or original.get("limit")!=p.LIMIT or set(original.get("arms",{}))!=set(p.ARMS)):
        raise ValueError("not a completed three-arm Phase 11 transfer failure")
    fixed=original["model_hashes"]
    if fixed.get(str(vae)) is None or not {p.RAW_SHA,p.Q4_SHA,p.REFINED_SHA,p.LOCK_SHA}<=set(fixed.values()):
        raise ValueError("immutable model identity missing")
    selection=out/"reviewed-sources.json"
    p.verify(selection,original["selection_sha256"])
    rows=p.read(selection)["sources"]
    if len(rows)!=p.TRAIN+p.HOLD: raise ValueError("wrong selection count")
    train={Path(r["source"]).stem.casefold() for r in rows if r["role"]=="train"}
    held={Path(r["source"]).stem.casefold() for r in rows if r["role"]=="holdout"}
    if len(train)!=p.TRAIN or len(held)!=p.HOLD or train&held: raise ValueError("wrong source split")
    for row in rows:
        src=out/"selected-images"/Path(row["source"]).name
        p.verify(src,row["source_sha256"]); p.verify(src.with_suffix(".txt"),row["caption_sha256"])
    caches=p.read(out/"cache-hashes.json")
    if len(caches)!=2*(p.TRAIN+p.HOLD): raise ValueError("wrong cache inventory")
    print("[Phase 11 recovery] verifying original model and cache hashes",flush=True)
    for f,h in {**fixed,**caches}.items(): p.verify(f,h)
    manifest_path=out/"transfer-input.json"
    manifest=p.read(manifest_path)
    if (manifest.get("raw_sha256")!=p.RAW_SHA or fixed.get(manifest["raw"])!=p.RAW_SHA
        or manifest.get("preview") is not True or set(manifest["adapters"])!=set(p.ARMS)):
        raise ValueError("invalid original transfer manifest")
    reference=None; sig=None
    for label in p.ARMS:
        rec=original["arms"][label]; folder=out/label
        attempt=p.read(folder/"attempt.json")
        if (rec.get("status")!="finished" or rec.get("returncode")!=0 or rec.get("completed_updates")!=p.LIMIT
            or rec.get("optimizer_class")!="MuonME" or any(rec.get(k)!=v for k,v in attempt.items())):
            raise ValueError("unverified finished arm: "+label)
        if reference is not None and (rec["optimizer_groups"]!=original["arms"][p.ARMS[0]]["optimizer_groups"]
            or rec["stream"]!=original["arms"][p.ARMS[0]]["stream"]):
            raise ValueError("unmatched optimizer/stream")
        trace_path=folder/"combined-trace.json"
        p.verify(trace_path,rec["trace_sha256"])
        trace=p.read(trace_path); p.check_trace(trace,reference,train,held)
        if reference is None: reference=trace
        adapter=folder/"adapter.safetensors"
        if Path(manifest["adapters"][label]).resolve()!=adapter.resolve(): raise ValueError("adapter path mismatch")
        p.verify(adapter,rec["final_sha256"])
        snap_path=folder/".fizgig_val_adapter.pt"
        snap=torch.load(snap_path,map_location="cpu",weights_only=True)
        if (len(snap["wanted"])!=p.HOLD or {p.item_stem(x,held) for x in snap["wanted"]}!=held
            or set(snap["wanted"])!=set(snap["batches"]) or snap["ts"]!=[.125,.375,.625,.875] or snap["seed"]!=42):
            raise ValueError("wrong held-out snapshot")
        value=fingerprint(snap)
        if value!=rec["snapshot_fingerprint"] or value!=manifest["snapshot_fingerprint"] or (sig is not None and sig!=value):
            raise ValueError("held-out snapshot changed")
        sig=value
    if Path(manifest["snapshot"]).resolve()!=(out/p.ARMS[0]/".fizgig_val_adapter.pt").resolve():
        raise ValueError("wrong reference snapshot path")
    return original,manifest,{**fixed,**caches}

def recover(out,vae):
    from filelock import FileLock
    from compression_suite import stream
    with FileLock(str(out/"phase11.lock"),timeout=0):
        original,manifest,files=evidence(out,vae)
        # Never overwrite training or original failed transfer evidence.
        dest=out/("transfer-recovery-"+str(time.time_ns()))
        dest.mkdir(exist_ok=False)
        report={**original,"status":"recovering","original_error":original["error"],
                "original_report_sha256":p.sha(out/"phase11-report.json"),
                "recovery_revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=p.ROOT,text=True).strip(),
                "training_repeated":False}
        report.pop("error",None)
        target=dest/"phase11-recovery-report.json"; p.write(target,report)
        try:
            m=dest/"transfer-input.json"; p.write(m,manifest)
            result=dest/"transfer-bf16.json"
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("combined_transfer.py")),
                "--repo",str(p.ROOT),"--manifest",str(m),"--precision","bf16","--out",str(result)],
                dest/"transfer-bf16.log",p.ROOT)
            if rc: raise RuntimeError("recovery BF16 transfer failed")
            transfer=p.read(result); p.check_transfer(transfer,manifest["adapters"],manifest["snapshot_fingerprint"])
            latents=dest/"phase11-preview-latents.pt"
            p.verify(latents,transfer["preview_latents_sha256"])
            report["transfer"]=transfer; p.write(target,report)
            rc=stream([sys.executable,"-u",str(Path(__file__).with_name("phase11_preview_decode.py")),
                "--vae",str(vae),"--input",str(latents),"--out",str(dest/"previews")],dest/"preview-decode.log",p.ROOT)
            if rc: raise RuntimeError("recovery preview decode failed")
            previews={f.stem:p.sha(f) for f in (dest/"previews").glob("*.png")}
            if set(previews)!={"no_adapter",*p.ARMS}: raise ValueError("missing preview output")
            for label,adapter in manifest["adapters"].items(): p.verify(adapter,original["arms"][label]["final_sha256"])
            for f,h in files.items(): p.verify(f,h)
            p.verify(out/"phase11-report.json",report["original_report_sha256"])
            report.update(status="completed",preview_hashes=previews)
        except BaseException as exc:
            report.update(status="error",error=str(exc)); raise
        finally:
            p.write(target,report)
            bundle=dest/"phase11-recovery-results.zip"
            with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob("*")):
                    rel=f.relative_to(out)
                    if (f.is_file() and f.suffix in (".json",".log",".toml",".png")
                        and not {"selected-images","cache"}&set(rel.parts)
                        and (not rel.parts[0].startswith("transfer-recovery-") or dest in f.parents)):
                        z.write(f,rel.as_posix())
            print("Recovery results bundle:",bundle,flush=True)
    return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=p.BASE/"q4-expanded-v1/portable-lora-v1")
    ap.add_argument("--vae",type=Path,required=True)
    a=ap.parse_args()
    return recover(a.out.resolve(),a.vae.resolve())

if __name__=="__main__":
    sys.exit(main())
