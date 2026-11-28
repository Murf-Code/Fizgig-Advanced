"""CPU-only synthetic rank-32 timing; run from repository with src on PYTHONPATH."""
import argparse
import math
import statistics
import time
import torch
from fizgig.training.selective_effective_score import pair_terms as ref
from fizgig.training.selective_effective_fast import pair_terms as fast


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,nargs="+",default=[1,2,5])
    p.add_argument("--repeats",type=int,default=5)
    args=p.parse_args()
    gen=torch.Generator().manual_seed(42)
    def rand(*shape): return torch.randn(shape,generator=gen,dtype=torch.float64)
    print("threads m n max_relative_term_error reference_ms candidate_ms speedup",flush=True)
    for nt in args.threads:
        torch.set_num_threads(nt)
        for m,n in [(1536,6144),(6144,6144),(6144,16384),(16384,6144)]:
            r=32; a,b=rand(r,n),rand(m,r)
            a0,b0=a+.01*rand(r,n),b+.01*rand(m,r)
            x,y=rand(m,r),rand(r,n)
            ga=(b.T@x)@y; gb=x@(y@a.T)
            inputs=(a.float(),b.float(),a0.float(),b0.float(),ga.float(),gb.float(),1.)
            first,second=ref(*inputs),fast(*inputs)
            err=max(abs(first[k]-second[k])/max(abs(first[k]),1e-30) for k in ("d2","p2","z2","dot"))
            assert first["compatible"]==second["compatible"]
            assert all(math.isclose(first[k],second[k],rel_tol=1e-7,abs_tol=1e-9) for k in ("d2","p2","z2","dot"))
            timings=[[],[]]
            for i in range(args.repeats):
                for j in ((0,1) if i%2==0 else (1,0)):
                    start=time.perf_counter()
                    (ref,fast)[j](*inputs)
                    timings[j].append(time.perf_counter()-start)
            t0,t1=map(statistics.median,timings)
            print(nt,m,n,err,round(t0*1000,2),round(t1*1000,2),round(t0/t1,2),flush=True)


if __name__=="__main__":
    main()
