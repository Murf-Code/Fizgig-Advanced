"""Clean offline Astra scoring timing on one hash-identified real probe.

Capture is explicitly opt-in and excluded from timings. Both selectors run
without shadow instrumentation or diagnostics inside the measured interval.
Actual scoring uses CPU FP64; this is not an end-to-end training benchmark.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import torch

from fizgig.training.selective_effective_score import pair_terms as reference,block_score
from fizgig.training.selective_effective_fast import pair_terms as fast
from fizgig.training.selective_effective_shadow import advance


def capture_requested(step,shadow):
    path=os.environ.get("FIZGIG_VESPER_CAPTURE_PROBE")
    return path if shadow and path and step==int(os.environ.get("FIZGIG_VESPER_CAPTURE_STEP","8")) else None


def write_capture(path,step,pairs,ema,decay,report):
    dest=Path(path)
    if dest.exists():
        raise FileExistsError(f"Vesper probe capture already exists: {dest}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".tmp")
    torch.save({"version":1,"step":step,"pairs":pairs,"ema":list(ema),
                "decay":decay,"expected_reference":report["reference_active"],
                "expected_fast":report["candidate_active"]},tmp)
    os.replace(tmp,dest)


def score(data,fn):
    scores={}
    for i,args in data["pairs"].items():
        terms=[fn(*a) for a in args]
        result=block_score(terms)
        if result["score"] is not None and result["observability"]>1e-12:
            scores[i]=result["score"]
    return advance(data["ema"],scores,data["decay"])


def benchmark(path,repeats=7,warmup=2,threads=None):
    if repeats<3 or warmup<1:
        raise ValueError("Require at least three repetitions and one warmup")
    if threads is not None:
        torch.set_num_threads(threads)
    path=Path(path)
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data.get("version")!=1 or len(data["pairs"])!=28 or sum(map(len,data["pairs"].values()))!=224:
        raise ValueError("Need a complete 28-block / 224-pair real Vesper probe")
    r,f=score(data,reference),score(data,fast)
    if (r[1]!=f[1] or r[1]!=data["expected_reference"] or f[1]!=data["expected_fast"]
            or any((x is None)!=(y is None) or (x is not None and abs(x-y)>1e-9)
                   for x,y in zip(r[0],f[0]))):
        raise RuntimeError("Astra timing input failed score/mask parity")
    functions=(reference,fast)
    for _ in range(warmup):
        for fn in functions: score(data,fn)
    times=[[],[]]
    for i in range(repeats):
        for j in ((0,1) if i%2==0 else (1,0)):
            t=time.perf_counter()
            score(data,functions[j])
            times[j].append(time.perf_counter()-t)
    med=[statistics.median(t) for t in times]
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return {"capture_sha256":h.hexdigest(),"probe":data["step"],"active":r[1],
            "reference_seconds":times[0],"fast_seconds":times[1],
            "reference_median_seconds":med[0],"fast_median_seconds":med[1],
            "speedup":med[0]/med[1],"threads":torch.get_num_threads(),
            "torch":str(torch.__version__),"scope":"CPU scoring only; capture, transfer and training excluded"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture")
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--threads",type=int)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    result=benchmark(a.capture,a.repeats,threads=a.threads)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
