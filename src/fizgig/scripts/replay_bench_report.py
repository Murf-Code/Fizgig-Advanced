"""External telemetry and same-input parity reports for the replay experiment."""
import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path


def sample(args):
    import psutil
    from fizgig.utils.shared_gpu_memory import read_windows_shared_bytes
    with open(args.output, "x", encoding="utf-8") as out:
        try:
            while True:
                gpu = None
                try:
                    p = subprocess.run(["nvidia-smi", "-i", args.gpu,
                        "--query-gpu=name,memory.total,memory.free,memory.used,clocks.sm,clocks.mem",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True,
                        check=True, timeout=5)
                    name, total, free, used, sm, mem = p.stdout.strip().split(",")
                    def clock(value):
                        try:
                            return float(value)
                        except ValueError:
                            return None
                    gpu = dict(name=name.strip(), total_mib=float(total), free_mib=float(free),
                               used_mib=float(used), sm_mhz=clock(sm), memory_mhz=clock(mem))
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                ram = psutil.virtual_memory()
                row = dict(wall=time.time(), gpu=gpu, host_used_bytes=ram.total-ram.available,
                           host_available_bytes=ram.available)
                row["shared_gpu_bytes"] = read_windows_shared_bytes()
                row["shared_sample_finished_wall"] = time.time()
                out.write(json.dumps(row)+"\n")
                out.flush()
                time.sleep(max(.1, args.interval))
        except KeyboardInterrupt:
            pass


def report(args):
    data = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    summary = data["summary"]
    rows = [r for r in data["rows"] if r["warm"]]
    print(json.dumps(summary, indent=2))
    if any(r.get("transfers") for r in rows):
        labels = sorted({k for r in rows for k in r.get("transfers", {})})
        for label in labels:
            vals = [r.get("transfers", {}).get(label, {}) for r in rows]
            print(label, json.dumps({k: statistics.median(v.get(k,0) for v in vals)
                for k in ("calls","bytes","host_ms","stream_ms")}))
    if args.telemetry:
        samples = [json.loads(line) for line in Path(args.telemetry).read_text(encoding="utf-8").splitlines() if line.strip()]
        samples = [r for r in samples if summary["wall_begin"] <= r["wall"] <= summary["wall_end"]]
        gpu = [r["gpu"] for r in samples if r["gpu"] is not None]
        names = {g["name"] for g in gpu}
        if len(names)>1:
            raise RuntimeError("Telemetry mixes GPU devices")
        shared = [r["shared_gpu_bytes"] for r in samples if r["shared_gpu_bytes"] is not None
                  and r["shared_sample_finished_wall"] <= summary["wall_end"]]
        print(json.dumps(dict(samples=len(samples), gpu_samples=len(gpu), gpu_names=sorted(names),
            sampled_min_dedicated_free_mib=min((g["free_mib"] for g in gpu),default=None),
            sampled_peak_dedicated_used_mib=max((g["used_mib"] for g in gpu),default=None),
            sampled_peak_shared_gpu_bytes=max(shared,default=None),
            sampled_peak_host_used_bytes=max((r["host_used_bytes"] for r in samples),default=None)),indent=2))
    for r in rows:
        before, after = r.get("selective_before"), r.get("selective")
        if before and after and (before.get("active_blocks") != after.get("active_blocks")
                or (after["optimizer_steps"] == after["warmup_updates"]
                    or (after["optimizer_steps"] > after["warmup_updates"] and
                        (after["optimizer_steps"]-after["warmup_updates"]) % after["reactivate_every"] == 0))):
            print("selective",r["step"],json.dumps(dict(before=before["active_blocks"],after=after["active_blocks"],
                  update=after["optimizer_steps"])))


def compare(args):
    import torch
    a,b = (torch.load(p,map_location="cpu",weights_only=True) for p in (args.baseline,args.candidate))
    for key in ("initial_sha256","input_sha256","item_sha256","selective_before"):
        if a[key] != b[key]:
            raise RuntimeError("Unmatched numerical comparison: "+key)
    if set(a["gradients"]) != set(b["gradients"]):
        raise RuntimeError("Gradient factor names differ")
    err2, ref2, largest, worst_rel = 0.,0.,0.,0.
    mismatches, missing, count = [], [], 0
    for k,x in a["gradients"].items():
        y = b["gradients"][k]
        if x is None or y is None:
            if x is not y:
                missing.append(k)
            continue
        if x.shape != y.shape or x.dtype != y.dtype or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise RuntimeError("Invalid gradient for "+k)
        count+=1
        d = x.double()-y.double()
        e=float(d.square().sum()); r=float(x.double().square().sum())
        err2+=e;ref2+=r;largest=max(largest,float(d.abs().max()))
        if r: worst_rel=max(worst_rel,math.sqrt(e/r))
        if not torch.equal(x,y):
            mismatches.append(k)
    update = {"status": "not captured (legacy artifact)"}
    if all(k in arm for arm in (a,b) for k in ("initial_parameters", "updated_parameters")):
        if set(a["initial_parameters"]) != set(b["initial_parameters"]) or any(set(arm["initial_parameters"]) != set(arm["updated_parameters"]) for arm in (a,b)):
            raise RuntimeError("Optimizer parameter names differ")
        e2, r2, mx, worst = 0., 0., 0., 0.
        for key, initial in a["initial_parameters"].items():
            bi = b["initial_parameters"][key]
            ap, bp = a["updated_parameters"][key], b["updated_parameters"][key]
            if not torch.equal(initial, bi) or any(x.shape != initial.shape or x.dtype != initial.dtype or not torch.isfinite(x).all() for x in (initial, bi, ap, bp)):
                raise RuntimeError("Invalid or unmatched optimizer parameter " + key)
            da, db = ap.double()-initial.double(), bp.double()-bi.double()
            diff = da-db
            err, ref = float(diff.square().sum()), float(da.square().sum())
            e2 += err; r2 += ref; mx = max(mx, float(diff.abs().max()))
            if ref:
                worst = max(worst, math.sqrt(err/ref))
        update = dict(status="compared", max_absolute=mx, relative_l2=math.sqrt(e2/r2) if r2 else None,
                      worst_nonzero_factor_relative_l2=worst)
    print(json.dumps(dict(loss_baseline=a["loss"],loss_candidate=b["loss"],
          loss_absolute_difference=abs(a["loss"]-b["loss"]), compared_factors=count,
          unequal_factors=len(mismatches), absent_gradient_mismatches=missing,
          gradient_max_absolute=largest, gradient_relative_l2=math.sqrt(err2/ref2) if ref2 else None,
          worst_nonzero_factor_relative_l2=worst_rel, optimizer_update=update),indent=2))
    if missing or not count:
        raise RuntimeError("Gradient availability comparison failed")
    # No invented numerical tolerance: compare repeated baseline runs before
    # deciding whether BF16 differences are within the observed noise envelope.


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    s=sub.add_parser("sample")
    s.add_argument("--output",required=True)
    s.add_argument("--gpu",default="0")
    s.add_argument("--interval",type=float,default=.25)
    s.set_defaults(fn=sample)
    r=sub.add_parser("report")
    r.add_argument("benchmark")
    r.add_argument("--telemetry")
    r.set_defaults(fn=report)
    c=sub.add_parser("compare")
    c.add_argument("baseline");c.add_argument("candidate")
    c.set_defaults(fn=compare)
    args=p.parse_args();args.fn(args)


if __name__ == "__main__":
    main()
