"""Verify and reference existing QH/Q4/Q6 archives. Never encode or overwrite weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import tomllib
import torch
from safetensors import safe_open
import native_codec as codec
import preparation_cache as pc
from fit_queue import atomic_json

LOCKED = {
    "qh2": ("qh-models", "d457aee4645229325bb2a89e3c1f0983e3f1b157e525c77dc78dfb9b73fd67fc"),
    "qh3": ("qh-models", "a8e7cb2664cc53e6312216ff61f6b26a775c2b50bfc6c573684962a64d4aad22"),
    "qh-mix25": ("qh-models", "43ebbf9da23e17afcd6958b68d2bef2c88abf8b2ba5327fb64705fcc32223d7c"),
    "q4-had": ("qh-models-q4", "b8c19f926409865ca6fca310df64488b9817d9c8cf093f75a2e4cb3be0f57ec7"),
}

def hash_with_progress(path, label):
    """Same SHA256 as native_codec.sha256, with bounded console progress."""
    path = Path(path)
    size = path.stat().st_size
    print(f"[QH verify] {label}: {size / 1024**3:.2f} GiB; reading SHA256", flush=True)
    digest = hashlib.sha256()
    done = 0
    last = time.monotonic()
    last_percent = 0
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            digest.update(chunk)
            done += len(chunk)
            now = time.monotonic()
            percent = min(100, int(100 * done / max(1, size)))
            if percent >= last_percent + 10 or now - last >= 5:
                print(f"[QH verify] {label}: {percent}% ({done / 1024**3:.2f} GiB read)", flush=True)
                last, last_percent = now, percent
    if done != size:
        raise ValueError("File size changed during verification: " + str(path))
    print(f"[QH verify] {label}: SHA256 complete", flush=True)
    return digest.hexdigest()


def select_archive(case, roots, raw_hash):
    if case in LOCKED:
        folder, expected = LOCKED[case]
        for root in roots:
            p = root / folder / (case + ".safetensors")
            if p.is_file():
                report = json.loads((p.parent/"prepare-report.json").read_text(encoding="utf-8"))
                row = report["archives"][case]
                if (report["status"] != "completed" or report["raw_sha256"] != raw_hash
                    or row["status"] != "finished" or row["sha256"] != expected
                    or p.stat().st_size != row["file_bytes"] or hash_with_progress(p, case + " archive") != expected):
                    raise ValueError("QH locked archive identity mismatch: "+str(p))
                return p, expected
        raise ValueError("Prepared archive missing: "+folder+"/"+case+".safetensors")
    if case != "q6-had":
        raise ValueError("Unexpected codec")
    # Reuse older complete Q6 cache even if encoder source hash has since changed.
    # Actual archive format, raw identity and saved checksum must still agree.
    directories = [root/"littlebit_comparisons"/"_compressed_cache" for root in roots]
    if os.environ.get("FIZGIG_LITTLEBIT_CACHE_DIR"):
        directories.insert(0, Path(os.environ["FIZGIG_LITTLEBIT_CACHE_DIR"]))
    for directory in dict.fromkeys(directories):
        for p in sorted(directory.glob("*.safetensors")):
            with safe_open(str(p), framework="pt", device="cpu") as f:
                specs = codec.manifest(f)
                if ((f.metadata() or {}).get("source_sha256") != raw_hash
                    or set(specs) != codec.ELIGIBLE
                    or any(s.get("codec") != case for s in specs.values())):
                    continue
            expected = pc.checksum_path(p).read_text(encoding="ascii").strip()
            if len(expected) != 64 or hash_with_progress(p, "Q6 archive") != expected:
                raise ValueError("compressed archive SHA256 mismatch")
            return p, expected
    raise ValueError("No matching checksummed complete Q6 Hadamard cache found; other QH arms need no rebuild.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","out","dataset","archives"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--case",choices=tuple(LOCKED)+("q6-had",),required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    report=a.out/"prepare.json"
    if report.exists():
        raise FileExistsError(report)
    start=time.monotonic()
    result={"case":a.case,"status":"checking","reused":True}
    try:
        torch.set_num_threads(min(8,os.cpu_count() or 4))
        raw_hash=hash_with_progress(a.raw, "original BF16 checkpoint")
        hold=Path(tomllib.loads(a.dataset.read_text(encoding="utf-8"))["general"]["holdout_file"])
        result.update(raw_sha256=raw_hash,holdout_sha256=codec.sha256(hold))
        stock=json.loads((a.out.parent/"stock"/"prepare.json").read_text(encoding="utf-8"))
        summary=json.loads((a.out.parent/"littlebit-report.json").read_text(encoding="utf-8"))
        if (stock.get("status")!="stock_verified" or summary["cases"]["stock"]["status"]!="finished"
            or any(stock[k]!=result[k] for k in ("raw_sha256","holdout_sha256"))):
            raise ValueError("Completed matching stock and holdout required")
        print(f"[QH verify] Checking {a.case} preparation report and archive", flush=True)
        archive,digest=select_archive(a.case,[a.archives,a.out.parent.parent.parent],raw_hash)
        with safe_open(str(a.raw),framework="pt",device="cpu") as raw, safe_open(str(archive),framework="pt",device="cpu") as f:
            specs=codec.manifest(f)
            if (set(f.keys())!=codec.ELIGIBLE or set(specs)!=codec.ELIGIBLE
                or (f.metadata() or {}).get("source_sha256")!=raw_hash):
                raise ValueError("Full archive/source identity mismatch")
            total=0
            print(f"[QH verify] Validating {len(specs)} packed projections", flush=True)
            for i,(key,spec) in enumerate(specs.items(),1):
                sl=raw.get_slice(key)
                if (sl.get_dtype()!="BF16" or spec["shape"]!=sl.get_shape()
                    or spec["codec"]!=a.case or spec["group"]!=64):
                    raise ValueError("Archive layout mismatch: "+key)
                tensor=f.get_tensor(key)
                codec.validate(tensor,spec)
                total+=tensor.nbytes
                if i == 1 or i % 8 == 0 or i == len(specs):
                    print(f"[QH verify] {i}/{len(specs)} projections validated", flush=True)
            layouts=[{k.split(".",2)[2]:s for k,s in specs.items() if k.startswith(f"blocks.{i}.")} for i in range(28)]
            if any(l!=layouts[0] for l in layouts):
                raise ValueError("Nonuniform classic swap layout")
        # Link where possible; copy only if needed, without modifying source.
        print("[QH verify] Publishing verified archive (hardlink or copy)", flush=True)
        method=pc.link_or_copy(archive,a.out/"compact.safetensors")
        result.update(status="ready",archive_source=str(archive),archive_sha256=digest,
                      archive_bytes=archive.stat().st_size,compact_projections=len(specs),
                      estimated_target_bytes_after_compression=total,
                      target_bytes_saved=stock["int8_target_bytes"]-total,publication=method)
        print(f"[QH] Reused {a.case}: {len(specs)} projections, {total} packed bytes ({method})",flush=True)
    except Exception as exc:
        result.update(status="error",error=str(exc))
        raise
    finally:
        result["seconds"]=time.monotonic()-start
        atomic_json(report,result)

if __name__=="__main__":
    main()
