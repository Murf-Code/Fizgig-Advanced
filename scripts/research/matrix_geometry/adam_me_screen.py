"""Combined Adam-family/Lion ME screening; no production optimizer registration.

Native execution and state layouts are the controls. Bounded AdamW splits
native parameter groups, so it is a research dispatch candidate, not a
checkpoint-compatible public implementation. bitsandbytes and Adafactor are
native per-tensor controls; do not label them new ME optimizers without savings.
"""
import argparse
import copy
import gc
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from muon_cuda_bench import INVENTORY

CASES = [
    ("adamw-fused", "adamw", "fused", 0),
    ("adamw-fused-128", "adamw", "fused", 128),
    ("adamw-fused-32", "adamw", "fused", 32),
    ("adamw-foreach", "adamw", "foreach", 0),
    ("adamw-foreach-128", "adamw", "foreach", 128),
    ("adamw-foreach-32", "adamw", "foreach", 32),
    ("adamw-single", "adamw", "single", 0),
    ("adamw8bit", "AdamW8bit", None, 0),
    ("pagedadamw8bit", "PagedAdamW8bit", None, 0),
    ("ademamix32", "AdEMAMix", None, 0),
    ("ademamix8bit", "AdEMAMix8bit", None, 0),
    ("pagedademamix8bit", "PagedAdEMAMix8bit", None, 0),
    ("lion32", "Lion", None, 0),
    ("lion8bit", "Lion8bit", None, 0),
    ("adafactor", "adafactor", None, 0),
]


def chunks(params, mib):
    """Bound group payload; not an allocator peak guarantee."""
    if not mib:
        return [{"params": params}]
    groups, part, size = [], [], 0
    cap = int(mib * 2**20)
    for p in params:
        cost = p.numel() * p.element_size()
        if part and size + cost > cap:
            groups.append({"params": part})
            part, size = [], 0
        part.append(p)
        size += cost
    if part:
        groups.append({"params": part})
    return groups


def make(ps, family, mode, budget, amsgrad=False):
    if family == "adamw":
        return torch.optim.AdamW(chunks(ps, budget), lr=.00025, weight_decay=.01,
                                 fused=mode == "fused", foreach=mode == "foreach",
                                 amsgrad=amsgrad)
    if family == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(ps, lr=.00025, scale_parameter=False, relative_step=False,
                         warmup_init=False, weight_decay=.01)
    import bitsandbytes as bnb
    kwargs = {"optim_bits": 32} if family in ("AdEMAMix", "Lion") else {}
    lr = .000025 if family.startswith("Lion") else .00025
    return getattr(bnb.optim, family)(ps, lr=lr, weight_decay=.01, **kwargs)


def leaves(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from leaves(v)


def inventory(opt):
    seen, by_dtype = set(), {}
    for t in leaves(opt.state):
        storage = t.untyped_storage()
        key = (str(t.device), storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            label = str(t.dtype) + "@" + str(t.device)
            by_dtype[label] = by_dtype.get(label, 0) + storage.nbytes()
    return {"unique_storage_bytes": sum(by_dtype.values()), "by_dtype_device": by_dtype}


def snapshot(ps, opt):
    return [(p.detach().cpu().clone(), {k: v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)
                                       for k,v in opt.state.get(p, {}).items()}) for p in ps]


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a,b)
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple,list)):
        return isinstance(b,type(a)) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a == b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    ap.add_argument("--rank", type=int, choices=(16,32,64), default=32)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output", default="adam-me-report.json")
    args = ap.parse_args()
    if args.steps < 2 or (args.device=="cpu" and not args.smoke):
        ap.error("Need at least two measured steps; CPU uses --smoke")
    if args.device=="cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    cuda = dev.type=="cuda"
    shapes = [(args.rank if a==16 else a,args.rank if b==16 else b)
              for a,b,n in INVENTORY for _ in range(n)]
    if args.smoke:
        shapes = [(32,32),(16,512),(512,16),(32,256),(256,32)] * 4
    # Tiny CPU budgets exercise actual group splitting without full GPU-sized allocations.
    budgets = {128: .125, 32: .03125} if args.smoke else {128:128,32:32}
    sync = lambda: torch.cuda.synchronize(dev) if cuda else None
    path = Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    report = dict(schema=2, scope="synthetic optimizer only; no training quality or allocator-fit claim",
                  device=torch.cuda.get_device_name(dev) if cuda else "cpu", torch=torch.__version__,
                  cuda_version=torch.version.cuda, platform=platform.platform(),
                  device_memory_note="Driver free memory sampled before and after each step, not a peak. Paged allocations may bypass the PyTorch allocator.",
                  rank=args.rank, smoke=args.smoke, factor_count=len(shapes),
                  factor_elements=sum(a*b for a,b in shapes), steps=args.steps, cases=[])
    def save():
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(path)
    report["status"] = "running"
    save()
    refs = {}
    failed = False
    for name,family,mode,nominal in CASES:
        print("Running",name,flush=True)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        budget = budgets.get(nominal,0)
        ps = opt = grads = p = grad = q = z = resumed = None
        try:
            g = torch.Generator(device=dev).manual_seed(42)
            ps = [torch.nn.Parameter(torch.randn(s,device=dev,generator=g)*.01) for s in shapes]
            grads = [torch.empty_like(p) for p in ps]
            opt = make(ps,family,mode,budget)
            records = []
            for step in range(args.steps+2):
                for i,(p,grad) in enumerate(zip(ps,grads)):
                    grad.normal_(generator=g)
                    p.grad = None if step % 3 == 1 and i % 5 == 0 else grad
                sync()
                before = torch.cuda.memory_allocated(dev) if cuda else None
                if cuda:
                    driver_free_before, driver_total = torch.cuda.mem_get_info(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                t=time.perf_counter()
                opt.step()
                sync()
                row={"ms":(time.perf_counter()-t)*1000}
                if cuda:
                    driver_free_after, _ = torch.cuda.mem_get_info(dev)
                    row.update(driver_free_before=driver_free_before, driver_free_after=driver_free_after,
                               driver_total=driver_total,
                               peak_allocated=torch.cuda.max_memory_allocated(dev),
                               peak_reserved=torch.cuda.max_memory_reserved(dev),
                               extra_allocated=torch.cuda.max_memory_allocated(dev)-before)
                records.append(row)
            finite=all(bool(torch.isfinite(p).all()) for p in ps)
            finite=finite and all(not t.is_floating_point() or bool(torch.isfinite(t).all())
                                  for t in leaves(opt.state))
            row=dict(name=name,status="finished",backend=type(opt).__name__,group_count=len(opt.param_groups),
                     group_payload_mib=budget,
                     largest_group_payload_bytes=max(sum(p.numel()*p.element_size() for p in group["params"])
                                                     for group in opt.param_groups),
                     finite=finite,state=inventory(opt),
                     median_warm_ms=statistics.median(x["ms"] for x in records[2:]),records=records)
            if cuda:
                row.update(peak_extra_warm_allocated=max(x["extra_allocated"] for x in records[2:]),
                           peak_total_allocated=max(x["peak_allocated"] for x in records),
                           peak_total_reserved=max(x["peak_reserved"] for x in records),
                           minimum_sampled_driver_free=min(min(x["driver_free_before"], x["driver_free_after"]) for x in records))
            if family=="adamw" and mode in ("fused","foreach"):
                snap=snapshot(ps,opt)
                if not nominal:
                    refs[mode]=snap
                elif mode in refs:
                    row["same_backend_bitwise"]=same(snap,refs[mode])
                    failed |= not row["same_backend_bitwise"]
                else:
                    row["same_backend_bitwise"]=None
                    failed=True
            if args.smoke and family=="adamw":
                # Same dispatch recipe, actual serialized state, skipped gradients.
                import io
                f=io.BytesIO()
                torch.save(opt.state_dict(),f)
                f.seek(0)
                q=[torch.nn.Parameter(p.detach().clone()) for p in ps]
                resumed=make(q,family,mode,budget)
                resumed.load_state_dict(torch.load(f,weights_only=True,map_location=dev))
                for p,z in zip(ps,q):
                    z.grad=None if p.grad is None else p.grad.clone()
                opt.step()
                resumed.step()
                row["resume_bitwise"]=same(snapshot(ps,opt),snapshot(q,resumed))
                failed |= not row["resume_bitwise"]
            failed |= not finite
        except Exception as exc:
            row=dict(name=name,status="error",error=repr(exc))
            # CPU backend limitations are recorded, never counted as a pass.
            # AdamW and Adafactor are required; CUDA requires all installed arms.
            if cuda or family in ("adamw","adafactor"):
                failed=True
        report["cases"].append(row)
        save()
        print({k:v for k,v in row.items() if k!="records"},flush=True)
        # Release previous-arm gradient buffers and loop references before the next peak.
        del ps,opt,grads,p,grad,q,z,resumed
    report["status"]="failed" if failed else ("complete_with_unverified_arms" if any(x["status"]!="finished" for x in report["cases"]) else "complete")
    save()
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
