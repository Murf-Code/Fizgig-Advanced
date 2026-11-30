"""Prepare the two full Krea2 compression candidates, reusing verified archives."""
import argparse
import json
import os
import time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
import native_codec as codec
import qh_overlay_runtime as overlay
from binary_rank_screen import KEYS
from fit_queue import atomic_json

PROTOCOL="compression-closeout-v1"


def read_target(report_path,report,key,s,raw_hash):
    row=next(r for r in report["projections"] if r["key"]==key)
    ar=row["candidates"]["overlay-3"]["archive"]
    path=(report_path.parent/ar["file"]).resolve()
    if path.parent!=report_path.parent.resolve() or codec.sha256(path)!=ar["sha256"]:
        raise ValueError("target archive identity mismatch: "+key)
    with safe_open(str(path),framework="pt",device="cpu") as f:
        meta=f.metadata()
        m,n=s["shape"]
        if (meta.get("protocol")!="qh-q4-overlay-v1" or meta.get("key")!=key
            or json.loads(meta["shape"])!=[m,n] or meta.get("source_sha256")!=raw_hash
            or meta.get("high_bits")!="4" or meta.get("tile_rows")!="16" or meta.get("group")!="64"
            or meta.get("transform")!="sylvester-h64"
            or json.loads(meta["mask_shape"])!=[m//16,n//64]
            or set(f.keys())!={"codes2","codes_hi","scales","mask"}):
            raise ValueError("target archive metadata mismatch")
        t={k:f.get_tensor(k) for k in f.keys()}
    a,b,c,d=overlay.lengths(s)
    if (t["scales"].dtype!=torch.bfloat16 or t["scales"].shape!=(m,n//64)
        or any(t[k].dtype!=torch.uint8 or t[k].shape!=(size,) for k,size in
               (("codes2",a),("codes_hi",b),("mask",d)))
        or sum(v.nbytes for v in t.values())!=ar["payload_bytes"]):
        raise ValueError("target archive tensor mismatch")
    p=torch.cat((t["codes2"],t["codes_hi"],t["scales"].contiguous().view(torch.uint8).flatten(),t["mask"]))
    overlay.validate(p,s,codec._unpack)
    return p


def verify(path,raw_hash,inventory,name):
    with safe_open(str(path),framework="pt",device="cpu") as f:
        specs=codec.manifest(f)
        if set(f.keys())!=codec.ELIGIBLE or set(specs)!=codec.ELIGIBLE or f.metadata().get("source_sha256")!=raw_hash:
            raise ValueError("full archive/source identity mismatch")
        total=0
        for key,s in specs.items():
            if s["shape"]!=inventory[key] or s["codec"]!=name:
                raise ValueError("archive layout mismatch: "+key)
            p=f.get_tensor(key)
            if name==overlay.NAME:
                overlay.validate(p,s,codec._unpack)
            else:
                codec.validate(p,s)
            total+=p.nbytes
    return total


def prepare(raw,q4,report_path,out,threads=8):
    torch.set_num_threads(threads)
    out.mkdir(parents=True,exist_ok=True)
    raw_hash=codec.sha256(raw)
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("protocol")!="qh-q4-overlay-v1" or report.get("status")!="completed"
        or report.get("raw_sha256")!=raw_hash or report.get("confirmation_scored") is not False
        or {r["key"] for r in report["projections"] if r["status"]=="finished"}!=set(KEYS)):
        raise ValueError("completed matching overlay report required")
    overlay_path=out/(overlay.NAME+".safetensors")
    report_file=out/"prepare-report.json"
    provenance={"protocol":PROTOCOL,"raw_sha256":raw_hash,"overlay_report_sha256":codec.sha256(report_path)}
    with safe_open(str(raw),framework="pt",device="cpu") as f:
        if not codec.ELIGIBLE<=set(f.keys()): raise ValueError("missing raw projections")
        inventory={k:f.get_slice(k).get_shape() for k in sorted(codec.ELIGIBLE)}
        if any(f.get_slice(k).get_dtype()!="BF16" for k in inventory):
            raise ValueError("raw BF16 required")
        if not q4.is_file():
            raise FileNotFoundError("existing full Q4 archive required: "+str(q4))
        q4_hash=codec.sha256(q4)
        # Existing verified Q4 preparation report supplies the expected checksum.
        q4report=json.loads((q4.parent/"prepare-report.json").read_text(encoding="utf-8"))
        q4row=q4report["archives"]["q4-had"]
        if (q4report["status"]!="completed" or q4report["raw_sha256"]!=raw_hash
            or q4row["sha256"]!=q4_hash or q4row["file_bytes"]!=q4.stat().st_size):
            raise ValueError("Q4 archive checksum/provenance mismatch")
        q4bytes=verify(q4,raw_hash,inventory,"q4-had")
        if overlay_path.exists():
            prior=json.loads(report_file.read_text(encoding="utf-8"))
            if (prior.get("status")!="completed" or any(prior.get(k)!=v for k,v in provenance.items())
                or prior["hybrid"]["sha256"]!=codec.sha256(overlay_path)
                or prior["q4"]["sha256"]!=q4_hash):
                raise ValueError("existing hybrid archive failed reuse verification")
            verify(overlay_path,raw_hash,inventory,overlay.NAME)
            print("Reusing verified full hybrid",flush=True)
            return prior
        if report_file.exists():
            raise FileExistsError("incomplete prior preparation; use a fresh output folder")
        start=time.monotonic()
        info={**provenance,"status":"running","projections":{},
              "q4":{"file":str(q4.resolve()),"sha256":q4_hash,"payload_bytes":q4bytes}}
        payload,specs={},{}
        try:
            for i,(key,(m,n)) in enumerate(inventory.items(),1):
                s=overlay.spec(m,n)
                if key in KEYS:
                    p=read_target(report_path,report,key,s,raw_hash)
                    policy="locked task-targeted"
                else:
                    p,actual=overlay.encode(f.get_tensor(key),codec._pack,codec._unpack)
                    if actual!=s: raise ValueError("shape policy mismatch")
                    policy="weight-only"
                payload[key]=p
                specs[key]=s
                info["projections"][key]={"policy":policy,"bytes":p.nbytes}
                info["seconds"]=time.monotonic()-start
                atomic_json(report_file,info)
                print(f"[hybrid prepare] {i}/{len(inventory)} {key}: {policy}",flush=True)
            tmp=overlay_path.with_suffix(".tmp")
            try:
                save_file(payload,str(tmp),metadata={codec.FORMAT:json.dumps(specs),
                    "source_sha256":raw_hash,"protocol":PROTOCOL,"overlay_report_sha256":provenance["overlay_report_sha256"]})
                actual=verify(tmp,raw_hash,inventory,overlay.NAME)
                with safe_open(str(tmp),framework="pt",device="cpu") as check:
                    for key,p in payload.items():
                        if not torch.equal(p,check.get_tensor(key)):
                            raise ValueError("archive roundtrip mismatch")
                cap=sum(m*n*3//8 for m,n in inventory.values())
                if tmp.stat().st_size>cap: raise ValueError("full archive exceeds 3-bit budget")
                if codec.sha256(raw)!=raw_hash or codec.sha256(q4)!=q4_hash:
                    raise ValueError("source changed during preparation")
                os.link(tmp,overlay_path)
            finally:
                tmp.unlink(missing_ok=True)
            info.update(status="completed",hybrid={"file":str(overlay_path.resolve()),
                "sha256":codec.sha256(overlay_path),"payload_bytes":actual,"file_bytes":overlay_path.stat().st_size,
                "targeted_projections":len(KEYS),"weight_only_projections":len(inventory)-len(KEYS)})
            return info
        except BaseException as exc:
            info.update(status="error",error=str(exc))
            raise
        finally:
            info["seconds"]=time.monotonic()-start
            atomic_json(report_file,info)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","q4","overlay-report","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--threads",type=int,default=8)
    a=ap.parse_args()
    if a.threads<1: ap.error("positive threads required")
    prepare(a.raw,a.q4,a.overlay_report,a.out,a.threads)

if __name__=="__main__":
    main()
