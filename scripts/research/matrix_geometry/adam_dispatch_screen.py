"""Research-only FP32 Adam-family dispatch screen.

Use original bitsandbytes 32-bit kernels for Lion/AdEMAMix. The candidate
shares contiguous parameter and moment slabs; each factor retains its own
step age. Dispatch only contiguous active ranges with equal age, never
update an absent gradient. AdEMAMix subranges need a contiguous two-moment
pack; charge that cost. Realistic arm copies independent autograd-like
gradients into a slab; bounded arm reuses one scratch slab serially; ideal arm writes gradient views directly. None is
a production trainer integration or a public checkpoint format.
"""
import argparse
import gc
import io
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import bitsandbytes as bnb
from adam_me_screen import inventory, snapshot, same
from muon_cuda_bench import INVENTORY

RECIPES = {
    "lion": dict(lr=2.5e-5, betas=(.9,.99), weight_decay=.01),
    "ademamix": dict(lr=.00025, betas=(.9,.999,.9999), alpha=5., eps=1e-8, weight_decay=.01),
}
CASES = [
    ("adamw-fused","adamw",0,"native"),
    ("adamw-fused-repeat","adamw",0,"native"),
    ("lion-native","lion",0,"native"),
    ("lion-slab32-pack","lion",32,"pack"),
    ("lion-slab128-pack","lion",128,"pack"),
    ("lion-slab128-bounded","lion",128,"bounded"),
    ("lion-slab128-ideal","lion",128,"ideal"),
    ("ademamix-native","ademamix",0,"native"),
    ("ademamix-slab32-pack","ademamix",32,"pack"),
    ("ademamix-slab32-bounded","ademamix",32,"bounded"),
    ("ademamix-slab128-pack","ademamix",128,"pack"),
    ("ademamix-slab128-ideal","ademamix",128,"ideal"),
]
FOCUSED = {"adamw-fused","adamw-fused-repeat","lion-native","lion-slab128-pack",
           "lion-slab128-bounded","ademamix-native","ademamix-slab32-pack",
           "ademamix-slab32-bounded"}


def groups(shapes, mib):
    out, part, size = [], [], 0
    cap = max(1,int(mib*2**20))
    for i,s in enumerate(shapes):
        n = s[0]*s[1]*4
        if part and size+n > cap:
            out.append(part)
            part, size = [], 0
        part.append(i)
        size += n
    if part:
        out.append(part)
    return out


class Slab:
    def __init__(self, shapes, indices, dev, family, generator, mode):
        self.indices = indices
        self.offsets = [0]
        for j in indices:
            a,b = shapes[j]
            self.offsets.append(self.offsets[-1]+a*b)
        n = self.offsets[-1]
        self.p = torch.empty(n,device=dev)
        self.g = None if mode=="bounded" else torch.empty_like(self.p)
        self.s1 = torch.zeros((2,n) if family=="ademamix" else (n,),device=dev)
        self.s2 = torch.zeros_like(self.p) if family=="ademamix" else None
        self.ages = [0]*len(indices)
        self.views = []
        for k,j in enumerate(indices):
            p = self.p[self.offsets[k]:self.offsets[k+1]].view(shapes[j])
            p.copy_(torch.randn(shapes[j],device=dev,generator=generator)*.01)
            self.views.append(p)

    def grad_view(self,k):
        return self.g[self.offsets[k]:self.offsets[k+1]].view_as(self.views[k])

    @torch.no_grad()
    def update(self, family, active, grads, mode, lr, scratch=None):
        cfg = RECIPES[family]
        betas = cfg["betas"]
        count, copied = 0, 0
        k=0
        while k<len(self.indices):
            if not active[self.indices[k]]:
                k+=1
                continue
            age=self.ages[k]+1
            end=k+1
            while end<len(self.indices) and active[self.indices[end]] and self.ages[end]+1==age:
                end+=1
            lo,hi=self.offsets[k],self.offsets[end]
            if mode=="bounded":
                # All copies and native kernels execute on the same current stream.
                # Reuse only the prefix needed for this active equal-age range.
                # No slab owns a second persistent gradient buffer in this mode.
                g_run=scratch[:hi-lo]
                for j in range(k,end):
                    a,b=self.offsets[j]-lo,self.offsets[j+1]-lo
                    g_run[a:b].view_as(self.views[j]).copy_(grads[self.indices[j]])
                    copied += self.views[j].numel()*4
            else:
                g_run=self.g[lo:hi]
                if mode=="pack":
                    for j in range(k,end):
                        self.grad_view(j).copy_(grads[self.indices[j]])
                        copied += self.views[j].numel()*4
            s1=self.s1[:,lo:hi] if family=="ademamix" else self.s1[lo:hi]
            packed=s1.contiguous()
            s2=None if self.s2 is None else self.s2[lo:hi]
            bnb.functional.optimizer_update_32bit(
                family,g_run,self.p[lo:hi],packed,betas[0],cfg.get("eps",0.),
                age,lr,state2=s2,beta2=betas[1],beta3=betas[2] if len(betas)==3 else 0.,
                alpha=cfg.get("alpha",0.),weight_decay=cfg["weight_decay"])
            if packed.data_ptr()!=s1.data_ptr():
                s1.copy_(packed)
                copied += 2*packed.numel()*4
            for j in range(k,end):
                self.ages[j]=age
            count+=1
            k=end
        return count,copied

    def factor_state(self,k):
        lo,hi=self.offsets[k:k+2]
        shape=self.views[k].shape
        s1=(self.s1[:,lo:hi].reshape(2,*shape) if self.s2 is not None
            else self.s1[lo:hi].view(shape))
        state={"step":self.ages[k],"state1":s1}
        if self.s2 is not None:
            state["state2"]=self.s2[lo:hi].view(shape)
        return state


class Candidate:
    def __init__(self,shapes,dev,family,budget,mode,generator):
        self.family,self.mode=family,mode
        self.slabs=[Slab(shapes,ids,dev,family,generator,mode) for ids in groups(shapes,budget)]
        self.scratch=(torch.empty(max(s.p.numel() for s in self.slabs),device=dev,dtype=self.slabs[0].p.dtype)
                      if mode=="bounded" else None)
        if self.scratch is not None:
            # A single factor can exceed the requested slab payload; report actual allocation.
            assert all(s.g is None and s.p.numel()<=self.scratch.numel() for s in self.slabs)
        self.params=[p for s in self.slabs for p in s.views]
        self.grads=([s.grad_view(k) for s in self.slabs for k in range(len(s.indices))]
                    if mode=="ideal" else [torch.empty_like(p) for p in self.params])

    def step(self,active,lr):
        calls,copies=0,0
        for s in self.slabs:
            n,b=s.update(self.family,active,self.grads,self.mode,lr,self.scratch)
            calls+=n
            copies+=b
        return calls,copies

    def snapshot(self):
        return [(p.detach().cpu().clone(),{k:v.detach().cpu().clone() if torch.is_tensor(v) else v
                                          for k,v in s.factor_state(j).items()})
                for s in self.slabs for j,p in enumerate(s.views)]

    def restore(self,rows):
        # Research-only portable per-factor state snapshot. No production loader claim.
        if len(rows)!=len(self.params):
            raise ValueError("factor count mismatch")
        for s in self.slabs:
            for k,j in enumerate(s.indices):
                p,state=rows[j]
                s.views[k].copy_(p)
                target=s.factor_state(k)
                for name in ("state1","state2"):
                    if name in target:
                        target[name].copy_(state[name])
                s.ages[k]=int(state["step"])

    def storage_bytes(self):
        return sum(s.s1.numel()*4+(0 if s.s2 is None else s.s2.numel()*4) for s in self.slabs)

    def staging_bytes(self):
        if self.scratch is not None:
            return self.scratch.numel()*self.scratch.element_size()
        return 0 if self.mode=="ideal" else sum(s.g.numel()*4 for s in self.slabs)


def native(shapes,dev,family,g):
    ps=[torch.nn.Parameter(torch.randn(s,device=dev,generator=g)*.01) for s in shapes]
    if family=="adamw":
        opt=torch.optim.AdamW(ps,lr=.00025,weight_decay=.01,fused=True)
    else:
        opt=getattr(bnb.optim,"Lion" if family=="lion" else "AdEMAMix")(ps,optim_bits=32,**RECIPES[family])
    return ps,[torch.empty_like(p) for p in ps],opt


def compare(a,b):
    # Compare weights, every moment, and exact per-factor step ages.
    if len(a)!=len(b):
        raise ValueError("factor count mismatch")
    max_abs=0.
    max_ref=0.
    allclose=True
    ages=True
    for (p,s),(q,t) in zip(a,b):
        if s.keys()!=t.keys():
            raise ValueError("state keys differ")
        for x,y in [(p,q)]+[(s[k],t[k]) for k in s if torch.is_tensor(s[k])]:
            max_abs=max(max_abs,float((x-y).abs().max()))
            max_ref=max(max_ref,float(y.abs().max()))
            allclose=allclose and torch.allclose(x,y,rtol=1e-6,atol=1e-8)
        ages=ages and s["step"]==t["step"]
    return dict(bitwise=same(a,b),allclose=allclose,step_ages_equal=bool(ages),
                max_abs=max_abs,max_reference_abs=max_ref)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    ap.add_argument("--ranks",nargs="+",type=int,choices=(16,32,64),default=[16,32,64])
    ap.add_argument("--steps",type=int,default=10)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--focused",action="store_true",help="Only native, matching packed and bounded scratch controls")
    ap.add_argument("--output",default="adam-dispatch-report.json")
    args=ap.parse_args()
    if args.steps<8 or (args.device=="cpu" and not args.smoke):
        ap.error("Need >=8 steps; CPU requires --smoke")
    dev=torch.device(args.device)
    cuda=dev.type=="cuda"
    if cuda and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    torch.set_num_threads(1)
    sync=lambda: torch.cuda.synchronize(dev) if cuda else None
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    report=dict(schema=1,scope="research dispatch; no full training or release checkpoint claim",
                torch=torch.__version__,bnb=bnb.__version__,platform=platform.platform(),
                device=torch.cuda.get_device_name(dev) if cuda else "cpu",smoke=args.smoke,
                steps=args.steps,focused=args.focused,cases=[],status="running")
    def save():
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(path)
    save()
    failed=False
    for rank in args.ranks:
        shapes=[(rank if a==16 else a,rank if b==16 else b) for a,b,n in INVENTORY for _ in range(n)]
        if args.smoke:
            shapes=[(rank,64),(128,rank),(rank,7),(1,rank),(rank,128)]*4
        refs={}
        # Small CPU gate: check every update, not only the final trajectory endpoint.
        reference_steps={}
        for name,family,mib,mode in CASES:
            if args.focused and name not in FOCUSED:
                continue
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            print(rank,name,flush=True)
            ps=grads=opt=candidate=g=snap=resumed=None
            try:
                g=torch.Generator(device=dev).manual_seed(42)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(dev)
                base= torch.cuda.memory_allocated(dev) if cuda else 0
                if mode=="native":
                    ps,grads,opt=native(shapes,dev,family,g)
                else:
                    budget=({32:.03125,128:.125}[mib] if args.smoke else mib)
                    candidate=Candidate(shapes,dev,family,budget,mode,g)
                    ps,grads=candidate.params,candidate.grads
                sync()
                setup_extra=torch.cuda.max_memory_allocated(dev)-base if cuda else None
                records=[]
                step_parity=[]
                is_reference=name in ("adamw-fused","lion-native","ademamix-native")
                if args.smoke and is_reference:
                    reference_steps[family]=[]
                for step in range(args.steps+2):
                    # Measure aligned ages first, then irregular masks and different ages.
                    # Explicit zero gradients are distinct from absent ones.
                    aligned = step < 6
                    active=[not(not aligned and step%4==1 and j%5==0) for j in range(len(ps))]
                    for j,grad in enumerate(grads):
                        grad.normal_(generator=g)
                        if step%4==2 and j%7==0:
                            grad.zero_()
                    if mode=="native":
                        for j,p in enumerate(ps):
                            p.grad=grads[j] if active[j] else None
                    lr=(RECIPES[family]["lr"] if family!="adamw" else .00025)*(1-.03*step)
                    sync()
                    before=torch.cuda.memory_allocated(dev) if cuda else 0
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(dev)
                    t=time.perf_counter()
                    if candidate is None:
                        opt.param_groups[0]["lr"]=lr
                        opt.step()
                        calls=sum(active) if family!="adamw" else None
                        copies=0
                    else:
                        calls,copies=candidate.step(active,lr)
                    sync()
                    row=dict(ms=(time.perf_counter()-t)*1000,calls=calls,copied_bytes=copies,
                             active_factors=sum(active),masked=not all(active),phase="aligned" if aligned else "irregular")
                    if cuda:
                        row.update(extra_allocated=torch.cuda.max_memory_allocated(dev)-before,
                                   peak_allocated=torch.cuda.max_memory_allocated(dev),
                                   peak_reserved=torch.cuda.max_memory_reserved(dev))
                    records.append(row)
                    if args.smoke:
                        current=candidate.snapshot() if candidate else snapshot(ps,opt)
                        if is_reference:
                            reference_steps[family].append(current)
                        else:
                            step_parity.append(same(current,reference_steps[family][step]))
                        del current
                snap=candidate.snapshot() if candidate else snapshot(ps,opt)
                finite=all(bool(torch.isfinite(p).all()) and all(not torch.is_tensor(v) or bool(torch.isfinite(v).all()) for v in s.values()) for p,s in snap)
                warm=records[2:]
                result=dict(rank=rank,name=name,status="finished",factor_count=len(shapes),
                            factor_elements=sum(a*b for a,b in shapes),finite=finite,
                            median_warm_ms=statistics.median(x["ms"] for x in warm),
                            aligned_median_ms=statistics.median(x["ms"] for x in warm if x["phase"]=="aligned"),
                            irregular_median_ms=statistics.median(x["ms"] for x in warm if x["phase"]=="irregular"),
                            full_gradient_median_ms=statistics.median(x["ms"] for x in warm if not x["masked"]),
                            masked_median_ms=statistics.median(x["ms"] for x in warm if x["masked"]),
                            state_bytes=candidate.storage_bytes() if candidate else inventory(opt)["unique_storage_bytes"],
                            extra_gradient_staging_bytes=candidate.staging_bytes() if candidate else 0,
                            records=records)
                if mode=="bounded":
                    result["gradient_scratch_is_single_buffer"]=all(s.g is None for s in candidate.slabs)
                    result["largest_slab_bytes"]=max(s.p.numel()*s.p.element_size() for s in candidate.slabs)
                    failed |= not result["gradient_scratch_is_single_buffer"] or result["extra_gradient_staging_bytes"]!=result["largest_slab_bytes"]
                if cuda:
                    result.update(setup_extra_allocated=setup_extra,
                                  peak_extra_warm_allocated=max(x["extra_allocated"] for x in warm),
                                  peak_total_allocated=max(x["peak_allocated"] for x in records),
                                  peak_total_reserved=max(x["peak_reserved"] for x in records))
                if args.smoke and not is_reference:
                    result["trajectory_steps_checked"]=len(step_parity)
                    result["trajectory_bitwise"]=all(step_parity)
                    result["first_mismatching_step"]=next((i+1 for i,ok in enumerate(step_parity) if not ok),None)
                    failed |= not result["trajectory_bitwise"]
                if is_reference:
                    refs[family]=snap
                else:
                    result["parity"]=compare(snap,refs[family])
                    # Exact parity is required before promotion; report any deviation,
                    # even within tolerance, as a failed candidate.
                    failed |= not result["parity"]["bitwise"]
                failed |= not finite
                if args.smoke and candidate:
                    f=io.BytesIO()
                    torch.save(snap,f)
                    f.seek(0)
                    resumed=Candidate(shapes,dev,family,budget,mode,torch.Generator(device=dev).manual_seed(0))
                    resumed.restore(torch.load(f,weights_only=True))
                    # Exercise a fresh gradient, a different missing-gradient mask,
                    # explicit zeros and a changed LR after serialized restoration.
                    resume_active=[j%3!=0 for j in range(len(ps))]
                    for j,(x,y) in enumerate(zip(candidate.grads,resumed.grads)):
                        x.normal_(generator=g)
                        if j%5==0:
                            x.zero_()
                        y.copy_(x)
                    candidate.step(resume_active,lr*.97)
                    resumed.step(resume_active,lr*.97)
                    result["research_resume_bitwise"]=same(candidate.snapshot(),resumed.snapshot())
                    failed |= not result["research_resume_bitwise"]
            except Exception as exc:
                result=dict(rank=rank,name=name,status="error",error=repr(exc))
                failed=True
            report["cases"].append(result)
            save()
            print({k:v for k,v in result.items() if k!="records"},flush=True)
            # Avoid lingering GPU references into subsequent arms.
            ps=grads=opt=candidate=g=snap=resumed=None
            p=grad=x=y=None
        refs.clear()
        reference_steps.clear()
    report["status"]="failed" if failed else "complete"
    save()
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
