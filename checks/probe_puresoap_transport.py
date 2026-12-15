"""Opt-in CPU/CUDA PureSOAP transport comparison; never writes model weights.

Run with PYTHONPATH=src. Uses the actual optimizer, not monkeypatched QR.
The replay oracle conditions on each arm's actual basis, and is not an
oracle for diffusion quality. Native is an unsafe disposable control.
"""
import argparse
import json
import math
import time

import torch
from fizgig.training.soap import SOAP


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def trace(shape, steps, seed, scenario, device, dtype):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(shape, generator=gen)
    values = [torch.zeros_like(base)]
    for i in range(1, steps + 1):
        g = torch.randn(shape, generator=gen)
        if scenario == "cold":
            g = base.clone()
            g[shape[0] // 2:] = 0
            if i % 11 == 0:
                g.zero_()
        elif scenario == "drift":
            g = .1 * g + base * (1 - i / steps)
        values.append(g)
    return [g.to(device=device, dtype=dtype) for g in values]


def run(args, mode, seed, scenario):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if mode == "native" and dtype != torch.float32:
        raise ValueError("Native SOAP control requires FP32")
    stream = trace((args.width, args.rank), args.steps, seed, scenario, device, dtype)
    p = torch.nn.Parameter(torch.zeros_like(stream[0]))
    opt = SOAP([p], lr=args.lr, max_precond_dim=args.cap, precondition_frequency=args.refresh,
               weight_decay=0.)
    if mode != "native":
        transport = {"guard-skip": "guard", "permutation-roundtrip": "permutation"}.get(mode, mode)
        opt.enable_puresoap(transport=transport, skip_roundtrip=mode not in ("guard", "permutation-roundtrip"),
                            telemetry=args.telemetry)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    p.grad = stream[0]
    sync(device)
    t = time.perf_counter()
    opt.step()
    sync(device)
    init_seconds = time.perf_counter() - t
    s = opt.state[p]
    beta = opt.param_groups[0]["betas"][0]
    eps = opt.param_groups[0]["eps"]
    rows = []
    history = []
    for i, g in enumerate(stream[1:], 1):
        # Save the actual old basis; the optimizer creates replacement Q on refresh.
        old = s["Q"]
        frame = {"Q": old}
        projected = opt.project(g.float(), frame)
        m = beta * s["exp_avg"] + (1 - beta) * projected
        v = beta * s["exp_avg_sq"] + (1 - beta) * projected.square()
        mass = 1 - beta ** i
        ratio = m.abs() / (math.sqrt(mass) * (v.sqrt() + eps))
        history.append(g.detach().cpu().double())
        # Exact historical diagonal in current basis, FP64 on CPU.
        z = torch.stack(history)
        if len(old[0]):
            z = old[0].detach().cpu().double().T @ z
        if len(old[1]):
            z = z @ old[1].detach().cpu().double()
        w = ((1 - beta) * beta ** torch.arange(i - 1, -1, -1, dtype=torch.float64))[:, None, None]
        oracle = (w * z).sum(0) / ((w * z.square()).sum(0).sqrt() + eps) / math.sqrt(mass)
        with torch.no_grad():
            p.zero_()
        p.grad = g
        sync(device)
        started = time.perf_counter()
        opt.step()
        sync(device)
        seconds = time.perf_counter() - started
        update = -opt.project(p.detach().float(), frame).cpu().double() / args.lr
        finite = bool(torch.isfinite(update).all())
        if not finite:
            return {"mode": mode, "seed": seed, "scenario": scenario, "failed_step": i}
        den = max(float(oracle.norm()), 1e-30)
        rows.append({"step": i, "refresh": i % args.refresh == 0, "seconds": seconds,
                     "max_lr": float(update.abs().max()),
                     "relative_error": float((update - oracle).norm()) / den,
                     "norm_ratio": float(update.norm()) / den,
                     "cosine": float(torch.nn.functional.cosine_similarity(update.flatten(), oracle.flatten(), dim=0)),
                     "material_violation_fraction": float((ratio > 1.00001).float().mean()),
                     "guard_stats": opt.last_transport_stats if args.telemetry and mode != "native" else None})
    tail = rows[args.refresh:] or rows
    import statistics
    return {"mode": mode, "seed": seed, "scenario": scenario, "shape": list(p.shape),
            "cap": args.cap, "dtype": args.dtype, "device": args.device, "init_seconds": init_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "mean_relative_error": statistics.mean(x["relative_error"] for x in tail),
            "mean_cosine": statistics.mean(x["cosine"] for x in tail),
            "mean_norm_ratio": statistics.mean(x["norm_ratio"] for x in tail),
            "peak_lr_multiple": max(x["max_lr"] for x in tail),
            "mean_violation_fraction": statistics.mean(x["material_violation_fraction"] for x in tail),
            "median_refresh_seconds": statistics.median([x["seconds"] for x in rows if x["refresh"]]) if any(x["refresh"] for x in rows) else None,
            "median_ordinary_seconds": statistics.median([x["seconds"] for x in rows if not x["refresh"]]) if any(not x["refresh"] for x in rows) else None,
            "steps": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--refresh", type=int, default=10)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=.00025)
    ap.add_argument("--seeds", type=int, nargs="+", default=[19])
    ap.add_argument("--scenarios", nargs="+", choices=["cold", "drift", "random"], default=["cold", "drift", "random"])
    ap.add_argument("--modes", nargs="+", choices=["native", "guard", "guard-skip", "permutation", "permutation-roundtrip", "overlap"],
                    default=["guard", "guard-skip", "permutation", "permutation-roundtrip", "overlap"])
    ap.add_argument("--telemetry", action="store_true")
    args = ap.parse_args()
    if min(args.width, args.rank, args.cap, args.refresh, args.steps) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("dimensions, steps, refresh and LR must be positive")
    torch.set_num_threads(1)
    for seed in args.seeds:
        for scenario in args.scenarios:
            for mode in args.modes:
                print(json.dumps(run(args, mode, seed, scenario)), flush=True)


if __name__ == "__main__":
    main()
