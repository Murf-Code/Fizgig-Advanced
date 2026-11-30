"""Isolated process RSS and full captured-block scoring timings (Linux CI).

Fixture creation is identical for every arm. ru_maxrss is lifetime peak RSS,
not exclusive scratch or a CUDA memory measurement. No speed assertions.
"""
import argparse
import json
import resource
import statistics
import time
import torch
from fizgig.training.selective_effective_parallel import ReferenceScorer
from fizgig.training.selective_effective_score import block_score
from test_selective_effective_exact import fixture,bits


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--rank",type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    gen=torch.Generator().manual_seed(99)
    pairs=[fixture(gen,6144,n,args.rank,0,torch.float32)
           for n in (6144,6144,6144,6144,16384,16384,16384,16384)]
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times=[]
    # One pool per probe, reused across three blocks. Reuses captured fixture
    # to isolate scoring rather than CPU transfer or allocator setup.
    for repeat in range(4):
        start=time.perf_counter()
        with ReferenceScorer(args.workers) as scorer:
            actual=scorer.workers
            results=[block_score(scorer.block(pairs)) for _ in range(3)]
        times.append(time.perf_counter()-start)
        assert all(bits(v)==bits(results[0]) for v in results)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("ASTRA_POOL_RSS "+json.dumps(dict(rank=args.rank,threads=args.threads,
        requested=args.workers,workers=actual,median_block_ms=statistics.median(times[1:])*1000/3,
        peak_rss_mib=peak/1024,fixture_peak_rss_mib=before/1024,
        delta_lifetime_peak_mib=(peak-before)/1024,score=results[0]["score"],
        times_ms=[t*1000/3 for t in times])),flush=True)

if __name__=="__main__": main()
