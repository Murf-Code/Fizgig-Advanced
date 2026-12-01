"""One-time CPU Q4 execution archive repacking, with exact inverse verification."""
import argparse
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import native_codec as codec
import q4_execution as ex
from fit_queue import atomic_json

PROTOCOL=ex.NAME


def prepare(source,expected,out,raw_sha):
    source=Path(source).resolve(); out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"q4-execution.safetensors"; manifest=out/"execution-report.json"
    if codec.sha256(source)!=expected: raise ValueError("source Q4 hash mismatch")
    provenance={"protocol":PROTOCOL,"source_sha256":expected,"raw_sha256":raw_sha}
    if dest.exists() or manifest.exists():
        if not dest.is_file() or not manifest.is_file(): raise ValueError("incomplete execution cache; use fresh directory")
        row=json.loads(manifest.read_text(encoding="utf-8"))
        if (any(row.get(k)!=v for k,v in provenance.items()) or row.get("status")!="completed"
            or row.get("archive_sha256")!=codec.sha256(dest)): raise ValueError("execution cache identity mismatch")
        with safe_open(str(dest),framework="pt",device="cpu") as g:
            specs=codec.manifest(g)
            if set(specs)!=codec.ELIGIBLE or set(g.keys())!=codec.ELIGIBLE or any(g.metadata().get(k)!=v for k,v in provenance.items()):
                raise ValueError("execution archive metadata mismatch")
            for key,s in specs.items(): ex.parts(g.get_tensor(key),s)
        print("[Q4 execution] Reusing verified archive",flush=True)
        return dest
    tmp=dest.with_suffix(".tmp")
    if tmp.exists(): raise FileExistsError(tmp)
    with safe_open(str(source),framework="pt",device="cpu") as f:
        specs=codec.manifest(f)
        if set(specs)!=codec.ELIGIBLE or set(f.keys())!=codec.ELIGIBLE or f.metadata().get("source_sha256")!=raw_sha:
            raise ValueError("invalid full Q4 source")
        payload={}
        for i,key in enumerate(sorted(specs),1):
            p=f.get_tensor(key)
            packed=ex.repack(p,specs[key])
            if packed.nbytes!=p.nbytes or not torch.equal(ex.restore(packed,ex.execution_spec(specs[key])),p):
                raise ValueError("nonlossless repack "+key)
            payload[key]=packed
            print(f"[Q4 execution] {i}/{len(specs)} {key}",flush=True)
        try:
            save_file(payload,str(tmp),metadata={codec.FORMAT:json.dumps({k:ex.execution_spec(s) for k,s in specs.items()}),**provenance})
            with safe_open(str(tmp),framework="pt",device="cpu") as g:
                if (set(g.keys())!=set(payload) or g.metadata().get("protocol")!=PROTOCOL
                    or codec.manifest(g)!={k:ex.execution_spec(s) for k,s in specs.items()}):
                    raise ValueError("execution archive metadata mismatch")
                for key,value in payload.items():
                    if not torch.equal(value,g.get_tensor(key)): raise ValueError("serialized payload mismatch")
            if codec.sha256(source)!=expected: raise ValueError("source changed")
            os.link(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
    atomic_json(manifest,{**provenance,"status":"completed","archive_sha256":codec.sha256(dest),
                          "file_bytes":dest.stat().st_size,"payload_bytes":sum(v.nbytes for v in payload.values()),
                          "projections":len(payload)})
    return dest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=8)
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    p=json.loads(a.prepared.read_text(encoding="utf-8"))
    if p.get("status")!="completed" or p.get("protocol")!="compression-closeout-v1":
        raise ValueError("completed compression preparation required")
    print(prepare(p["q4"]["file"],p["q4"]["sha256"],a.out,p["raw_sha256"]))


if __name__=="__main__": main()
