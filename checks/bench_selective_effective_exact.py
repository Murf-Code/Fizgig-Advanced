"""Reproducible CPU comparison; no performance assertions in noisy CI."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time
import torch
from fizgig.training.selective_effective_score import pair_terms as reference
from fizgig.training.selective_effective_exact import pair_terms as exact
from fizgig.training.selective_effective_fast import pair_terms as fast
from test_selective_effective_exact import fixture,bits

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--repeats",type=int,default=5)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    gen=torch.Generator().manual_seed(392)
    print(json.dumps({"torch":torch.__version__,"threads":args.threads,"repeats":args.repeats,
                      "available_cpus":len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()}),flush=True)
    for m,n,r in [(6144,6144,16),(6144,6144,32),(6144,16384,32),(6144,6144,64)]:
        pair=fixture(gen,m,n,r,0,torch.float32)
        ref=reference(*pair); out=exact(*pair)
        assert bits(ref)==bits(out)
        funcs=[reference,exact,fast]
        for f in funcs: f(*pair)
        rows=[[],[],[]]
        metrics={}
        for i in range(args.repeats):
            for j in [(i+k)%3 for k in range(3)]:
                start=time.perf_counter()
                if j==2: funcs[j](*pair,metrics=metrics)
                else: funcs[j](*pair)
                rows[j].append(time.perf_counter()-start)
        med=[statistics.median(x) for x in rows]
        print("ASTRA_BENCH "+json.dumps(dict(m=m,n=n,rank=r,reference_ms=med[0]*1000,
              exact_ms=med[1]*1000,fast_ms=med[2]*1000,exact_speedup=med[0]/med[1],
              fast_speedup=med[0]/med[2],fast_fallbacks=metrics.get("fallbacks",0),
              samples_ms=[[x*1000 for x in t] for t in rows])),flush=True)

    # A synthetic 8-pair block: bounded pair-level parallelism, with the same
    # fixed Torch intra-op setting for every arm. Pool creation is included.
    # No trainer-wide thread setting is modified by library code.
    pairs=[fixture(gen,6144,n,32,0,torch.float32)
           for n in (6144,6144,6144,6144,16384,16384,16384,16384)]
    def evaluate(fn,workers):
        if workers==1: return [fn(*a) for a in pairs]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda a:fn(*a),pairs))
    baseline=evaluate(reference,1)
    arms=[("reference_serial",reference,1),("exact_serial",exact,1),("gram_serial",fast,1)]
    if args.threads==1:
        arms.extend([("reference_pool2",reference,2),("exact_pool2",exact,2),
                     ("reference_pool4",reference,4),("exact_pool4",exact,4),
                     ("gram_pool2",fast,2),("gram_pool4",fast,4)])
    elif args.threads==2:
        arms.extend([("reference_pool2",reference,2),("gram_pool2",fast,2)])
    def verify(label,out):
        if label.startswith("gram"):
            import math
            for a,b in zip(out,baseline):
                assert (a is None)==(b is None)
                if a is not None:
                    assert a["compatible"]==b["compatible"]
                    assert all(math.isclose(a[k],b[k],rel_tol=1e-7,abs_tol=1e-12)
                               for k in ("dot","d2","z2","p2","consistency_error")),label
        else:
            assert [bits(v) for v in out]==[bits(v) for v in baseline],label
    times={label:[] for label,_,_ in arms}
    for label,fn,w in arms:
        out=evaluate(fn,w)
        verify(label,out)
    for i in range(min(args.repeats,3)):
        for label,fn,w in arms[i%len(arms):]+arms[:i%len(arms)]:
            start=time.perf_counter()
            out=evaluate(fn,w)
            times[label].append(time.perf_counter()-start)
            verify(label,out)
    med={k:statistics.median(v) for k,v in times.items()}
    print("ASTRA_BLOCK_BENCH "+json.dumps(dict(threads=args.threads,pairs=len(pairs),
          medians_ms={k:v*1000 for k,v in med.items()},
          speedups={k:med["reference_serial"]/v for k,v in med.items()},
          samples_ms={k:[x*1000 for x in v] for k,v in times.items()})),flush=True)
if __name__=="__main__": main()
