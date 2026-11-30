"""Reproducible CPU comparison; no performance assertions in noisy CI."""
import argparse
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
    print(json.dumps({"torch":torch.__version__,"threads":args.threads,"repeats":args.repeats}),flush=True)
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
if __name__=="__main__": main()
