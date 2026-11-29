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
from qh_reuse import hash_with_progress,select_archive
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
            if a.case=="stock":
                row["status"]="stock_verified"
                return
            root=a.out.parent
            stock=json.loads((root/"stock"/"prepare.json").read_text(encoding="utf-8"))
            summary=json.loads((root/"littlebit-report.json").read_text(encoding="utf-8"))
            if stock["status"]!="stock_verified" or summary["cases"]["stock"]["status"]!="finished" or any(stock[k]!=row[k] for k in ("raw_sha256","holdout_sha256")):
                raise ValueError("completed matching native stock run required")
            if base=="stock":
                row["status"]="native_control"
                return
            if a.case.endswith("-fp32"):
                prior=json.loads((root/base/"prepare.json").read_text(encoding="utf-8"))
                source=root/base/"compact.safetensors"
                if prior["status"]!="ready" or any(prior[k]!=row[k] for k in ("raw_sha256","holdout_sha256")):
                    raise ValueError("missing paired native-precision archive")
                if hash_with_progress(source,"paired archive")!=prior["archive_sha256"]:
                    raise ValueError("paired archive changed")
                link_or_copy(source,archive)
                row.update({k:v for k,v in prior.items() if k not in ("case","status","seconds")})
                row.update(status="ready",case=a.case,reused=True)
                return
            payload={}; specs={}
            source=None
            if base=="q4-had":
                source,digest=select_archive(base,[a.archives,root.parent.parent],raw_hash)
                row["parent_archive_sha256"]=digest
            for i,key in enumerate(sorted(KEYS),1):
                print(f"[Precision retest] {base}: {i}/28 {key}",flush=True)
                w=raw.get_tensor(key)
                if source:
                    with safe_open(str(source),framework="pt",device="cpu") as q:
                        p=q.get_tensor(key); spec=codec.manifest(q)[key]
                else:
                    p,spec=codec.encode(w,NAMES[base],rank=512,group=64)
                codec.validate(p,spec)
                if spec["shape"]!=list(w.shape) or spec["codec"]!=NAMES[base]:
                    raise ValueError("unexpected packed projection")
                payload[key]=p.cpu().contiguous(); specs[key]=spec
                row["projections"].append({"key":key,"shape":list(w.shape),"packed_bytes":p.nbytes,
                    "weight_relative_l2":weight_error(w,p,spec),"codec":spec["codec"]})
                atomic_json(report,row)
                del w,p
            if hash_with_progress(a.raw,"raw source recheck")!=raw_hash:
                raise ValueError("raw source changed during preparation")
            tmp=archive.with_suffix(".tmp")
            try:
                save_file(payload,str(tmp),metadata={codec.FORMAT:json.dumps(specs),"source_sha256":raw_hash})
                tmp.replace(archive)
            finally:
                tmp.unlink(missing_ok=True)
            packed=sum(p.nbytes for p in payload.values())
            original=sum(sizes[k][0]*sizes[k][1]+4*sizes[k][0] for k in KEYS)
            row.update(status="ready",reused=False,archive_sha256=hash_with_progress(archive,"new matched archive"),
                       archive_bytes=archive.stat().st_size,compact_projections=len(specs),packed_bytes=packed,
                       target_bytes_saved=original-packed,estimated_target_bytes_after_compression=total-original+packed)
    except Exception as e:
        row.update(status="error",error=str(e))
        raise
    finally:
        row["seconds"]=time.monotonic()-start
        atomic_json(report,row)

if __name__=="__main__":
    main()
