"""Matched real-weight pilot: 28 attention-K projections, rest native INT8.
Pure rank512 LittleBit-inspired factors, not a reproduction of the published method.
No screening cutoff: keep compression distortion visible independent of learning.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import tomllib
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import native_codec as codec
import geometry_codec as geo
from qh_reuse import hash_with_progress
from preparation_cache import link_or_copy
from fit_queue import atomic_json

KEYS={f"blocks.{i}.attn.wk.weight" for i in range(28)}
NAMES={"q4-had":"q4-had","lb1-r512":"littlebit","lb2-r512":"littlebit2"}

def weight_error(w,p,s):
    # Relative Frobenius error; binary factors decoded in FP32, Q4 in BF16.
    den=0.; num=0.
    if s["codec"]=="q4-had":
        for i in range(0,len(w),128):
            j=min(i+128,len(w))
            ref=geo.hadamard(w[i:j].float())
            rec=geo._decode_tile(p,s,i,j,torch.bfloat16,codec._unpack).float()
            den+=float(ref.double().square().sum())
            num+=float((rec-ref).double().square().sum())
    else:
        a,b=codec.factors(p,s,torch.float32)
        for i in range(0,len(w),128):
            ref=w[i:i+128].float()
            rec=b[i:i+128]@a
            den+=float(ref.double().square().sum())
            num+=float((rec-ref).double().square().sum())
    return (num/max(den,1e-30))**.5

BINARY_RANK=512

def shared_paths(root,base):
    folder=root/"_precision_archives"/base
    return folder/"compact.safetensors",folder/"prepare.json"


def prepare_shared(root,base,raw,raw_path,raw_hash,sizes,total):
    """Publish before either optimizer arm runs; no arm owns the archive."""
    archive,report=shared_paths(root,base)
    archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists() or report.exists():
        raise FileExistsError("Shared preparation already exists; use a fresh comparison: "+str(archive.parent))
    start=time.monotonic()
    row={"status":"checking","codec":NAMES[base],"raw_sha256":raw_hash,
         "archive_origin":"fresh raw BF16 encoding","projections":[]}
    try:
        payload={}; specs={}
        for i,key in enumerate(sorted(KEYS),1):
            print(f"[Precision retest] Preparing shared {base}: {i}/{len(KEYS)} {key}",flush=True)
            w=raw.get_tensor(key)
            p,spec=codec.encode(w,NAMES[base],rank=0 if base=="q4-had" else BINARY_RANK,group=64)
            codec.validate(p,spec)
            if spec["shape"]!=list(w.shape) or spec["codec"]!=NAMES[base]:
                raise ValueError("unexpected packed projection: "+key)
            payload[key]=p.cpu().contiguous(); specs[key]=spec
            row["projections"].append({"key":key,"shape":list(w.shape),"packed_bytes":p.nbytes,
                "weight_relative_l2":weight_error(w,p,spec),"codec":spec["codec"]})
            atomic_json(report,row)
            del w,p
        if hash_with_progress(raw_path,"raw source recheck")!=raw_hash:
            raise ValueError("raw source changed during preparation")
        tmp=archive.with_suffix(".tmp")
        try:
            save_file(payload,str(tmp),metadata={codec.FORMAT:json.dumps(specs),"source_sha256":raw_hash})
            tmp.replace(archive)
        finally:
            tmp.unlink(missing_ok=True)
        packed=sum(p.nbytes for p in payload.values())
        original=sum(sizes[k][0]*sizes[k][1]+4*sizes[k][0] for k in KEYS)
        if packed>=original:
            raise ValueError("shared archive is not smaller than native INT8")
        row.update(status="ready",archive_sha256=hash_with_progress(archive,"shared "+base),
                   archive_bytes=archive.stat().st_size,compact_projections=len(specs),packed_bytes=packed,
                   target_bytes_saved=original-packed,estimated_target_bytes_after_compression=total-original+packed)
        return row
    except Exception as e:
        row.update(status="error",error=str(e))
        raise
    finally:
        row["seconds"]=time.monotonic()-start
        atomic_json(report,row)


def verify_shared(root,base,raw_hash,sizes,expected):
    source,report=shared_paths(root,base)
    if not source.is_file() or not report.is_file():
        raise ValueError("Shared archive missing before "+base+" training; start a fresh precision comparison.")
    prior=json.loads(report.read_text(encoding="utf-8"))
    if (prior.get("status")!="ready" or prior.get("codec")!=NAMES[base]
        or prior.get("raw_sha256")!=raw_hash or prior.get("archive_sha256")!=expected
        or source.stat().st_size!=prior.get("archive_bytes")
        or hash_with_progress(source,"shared "+base)!=expected):
        raise ValueError("Shared archive identity mismatch: "+str(source))
    with safe_open(str(source),framework="pt",device="cpu") as f:
        specs=codec.manifest(f)
        if (set(f.keys())!=KEYS or set(specs)!=KEYS or
            (f.metadata() or {}).get("source_sha256")!=raw_hash):
            raise ValueError("Shared archive inventory/source mismatch")
        for key,s in specs.items():
            if s["shape"]!=sizes[key] or s["codec"]!=NAMES[base]:
                raise ValueError("Shared archive layout mismatch: "+key)
            if (base=="q4-had" and s.get("group")!=64) or (base!="q4-had" and s.get("rank")!=BINARY_RANK):
                raise ValueError("Shared archive compression settings mismatch: "+key)
            codec.validate(f.get_tensor(key),s)
    return source,prior


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","dataset","out","archives"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--case",required=True)
    a=ap.parse_args()
    base=a.case.removesuffix("-fp32")
    if base not in NAMES and base!="stock": ap.error("invalid retest case")
    a.out.mkdir(parents=True,exist_ok=True)
    report=a.out/"prepare.json"; archive=a.out/"compact.safetensors"
    if report.exists() or archive.exists(): ap.error("fresh preparation required")
    start=time.monotonic()
    row={"status":"checking","case":a.case,"scope":"28 attention-K weights; remaining targets native INT8","projections":[]}
    try:
        torch.set_num_threads(min(8,os.cpu_count() or 4))
        raw_hash=hash_with_progress(a.raw,"raw BF16")
        hold=Path(tomllib.loads(a.dataset.read_text(encoding="utf-8"))["general"]["holdout_file"])
        row.update(raw_sha256=raw_hash,holdout_sha256=codec.sha256(hold))
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw:
            if not codec.ELIGIBLE<=set(raw.keys()) or any(raw.get_slice(k).get_dtype()!="BF16" for k in codec.ELIGIBLE):
                raise ValueError("expected original BF16 base")
            sizes={k:raw.get_slice(k).get_shape() for k in codec.ELIGIBLE}
            total=sum(m*n+4*m for m,n in sizes.values())
            row["int8_target_bytes"]=total
            root=a.out.parent
            if a.case=="stock":
                # Prepare all three archives BEFORE the first training run.
                row["shared_archives"]={}
                for name in NAMES:
                    print("[Precision retest] Preparing "+name+" before training",flush=True)
                    record=prepare_shared(root,name,raw,a.raw,raw_hash,sizes,total)
                    verify_shared(root,name,raw_hash,sizes,record["archive_sha256"])
                    row["shared_archives"][name]=record
                    atomic_json(report,row)
                if row["shared_archives"]["lb1-r512"]["packed_bytes"]!=row["shared_archives"]["lb2-r512"]["packed_bytes"]:
                    raise ValueError("Binary formats are not matched in packed bytes")
                row["status"]="stock_verified"
                return
            stock=json.loads((root/"stock"/"prepare.json").read_text(encoding="utf-8"))
            summary=json.loads((root/"littlebit-report.json").read_text(encoding="utf-8"))
            if (stock.get("status")!="stock_verified" or summary["cases"]["stock"]["status"]!="finished"
                or any(stock[k]!=row[k] for k in ("raw_sha256","holdout_sha256"))
                or set(stock.get("shared_archives",{}))!=set(NAMES)):
                raise ValueError("Completed matching stock run and all shared archives required; use a fresh comparison.")
            if base=="stock":
                row["status"]="native_control"
                return
            source,prior=verify_shared(root,base,raw_hash,sizes,stock["shared_archives"][base]["archive_sha256"])
            publication=link_or_copy(source,archive)
            row.update({k:v for k,v in prior.items() if k not in ("status","seconds")})
            row.update(status="ready",reused=True,archive_source=str(source),publication=publication)
    except Exception as e:
        row.update(status="error",error=str(e))
        raise
    finally:
        row["seconds"]=time.monotonic()-start
        atomic_json(report,row)

if __name__=="__main__":
    main()
