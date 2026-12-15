"""Read-only INT4 backend qualification; run with Forge's existing Python.
No model conversion, install, production monkeypatch or CUDA kernel changes.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

import torch
import torch.nn.functional as F
from safetensors import safe_open

FORMAT = "fizgig-independent-compact-v2"
PROTOCOL = "q4-nibble-execution-v2"
DEFAULT_CASES = {
    "tproj.1.weight": [1, 8, 9, 256, 257],
    "blocks.0.attn.wq.weight": [1, 8, 9, 128, 256, 257, 1024, 4096],
    "blocks.0.attn.wk.weight": [128, 1024, 4096],
    "blocks.0.mlp.up.weight": [128, 1024, 4096],
    "blocks.0.mlp.down.weight": [128, 1024, 4096],
    "txtfusion.layerwise_blocks.0.attn.wq.weight": [128, 512, 2048],
}
FULL_ROWS = [1, 8, 9, 32, 128, 256, 257, 512, 1024, 2048, 4096, 8192]


def find_extension():
    for p in (Path.cwd() / "extensions/fizgig-refined-int4/scripts/fizgig_refined_int4.py",
              Path(__file__).resolve().parents[1] / "scripts/fizgig_refined_int4.py"):
        if p.is_file():
            return p
    raise FileNotFoundError("Run from Forge root or pass --extension PATH")


def load_extension(path):
    spec = importlib.util.spec_from_file_location("fizgig_benchmark_reference", path)
    mod = importlib.util.module_from_spec(spec)
    old = os.environ.get("FIZGIG_INT4_TEST_IMPORT")
    os.environ["FIZGIG_INT4_TEST_IMPORT"] = "1"
    try:
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            os.environ.pop("FIZGIG_INT4_TEST_IMPORT", None)
        else:
            os.environ["FIZGIG_INT4_TEST_IMPORT"] = old
    if mod.PROTOCOL != PROTOCOL:
        raise ValueError("Unsupported reference codec")
    return mod


def awq_args(ext, payload, shape):
    q, scale = ext.parts(payload, shape)
    # The byte view shares original storage. CK requires (K/G,N) scales.
    # The same contiguous tensor serves as zero and scale: no duplicate zeros.
    st = scale.T.contiguous()
    return q.view(torch.int8), st, st


def route(rows, limit):
    return "dense_decode_matmul" if rows > limit else ("small_row_gemv" if rows <= 8 else "fused_mma")


def arithmetic_probe():
    q = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    # All positive finite normal BF16 scale bit patterns up to 2**0.
    scales = torch.arange(0x0080, 0x3f81, dtype=torch.int16).view(torch.bfloat16).float()
    # Restrict finite products: scale <= 1.
    native = ((q - 7) * scales).bfloat16()
    separate = (((q - 8).bfloat16() * scales.bfloat16()) + scales.bfloat16())
    single = ((q - 8) * scales + scales).bfloat16()
    s = torch.tensor(.1259765625, dtype=torch.bfloat16)
    code = torch.tensor(2, dtype=torch.bfloat16)
    result = dict(values=native.numel(), separate_mismatches=int((native != separate).sum()),
                  single_mismatches=int((native != single).sum()),
                  example_native=float((code-7)*s), example_separate=float((code-8)*s+s))
    assert result["example_native"] == -.62890625
    assert result["example_separate"] == -.6328125
    assert result["single_mismatches"] == 0
    return result


def self_test(ext):
    assert route(8, 256) == "small_row_gemv"
    assert route(9, 256) == "fused_mma"
    assert route(256, 256) == "fused_mma"
    assert route(257, 256) == "dense_decode_matmul"
    q = torch.arange(16, dtype=torch.uint8).repeat(8).reshape(2, 64)
    scales = torch.tensor([[.1259765625], [.0625]], dtype=torch.bfloat16)
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    payload = torch.cat([packed.flatten(), scales.view(torch.uint8).flatten()])
    a, b, c = awq_args(ext, payload, (2, 64))
    assert a.data_ptr() == payload.data_ptr() and b.data_ptr() == c.data_ptr()
    assert torch.equal(b.T, scales)
    assert torch.equal(ext.decode(payload, (2, 64)), ((q.float()-7)*scales.float()).bfloat16())
    print(json.dumps(arithmetic_probe(), indent=2))
    print("CPU codec, alias, dispatch and rounding checks passed")


def errors(out, ref):
    if not torch.isfinite(out).all() or not torch.isfinite(ref).all():
        return {"finite": False}
    a,b = out.float(),ref.float()
    diff = a - b
    rms = b.square().mean().sqrt().item()
    an,bn = a.norm().item(),b.norm().item()
    cos = (a.flatten().dot(b.flatten()).item()/(an*bn)) if an and bn else (1. if an==bn else 0.)
    # Report localized errors without letting near-zero channels dominate ratios.
    d2=diff.reshape(-1,diff.shape[-1]).square()
    b2=b.reshape(-1,b.shape[-1]).square()
    row_rel=(d2.mean(1).sqrt()/b2.mean(1).sqrt().clamp_min(max(rms*1e-3,1e-30)))
    col_rel=(d2.mean(0).sqrt()/b2.mean(0).sqrt().clamp_min(max(rms*1e-3,1e-30)))
    return {"finite": True, "bitwise": bool(torch.equal(out, ref)),
            "different_fraction": (out != ref).float().mean().item(),
            "relative_l2": diff.square().mean().sqrt().item() / max(rms, 1e-30),
            "cosine": max(-1.,min(1.,cos)), "max_row_relative_l2":row_rel.max().item(),
            "max_channel_relative_l2":col_rel.max().item(),
            "max_abs": diff.abs().max().item()}


def measure(fn, warmup, repeats):
    # Per-route steady-state timing, cold invocation separate. No profiler in timing.
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    cold = time.perf_counter()
    y = fn()
    torch.cuda.synchronize()
    first_timed_ms = (time.perf_counter() - cold)*1000
    del y
    for _ in range(warmup):
        y = fn()
        del y
    torch.cuda.synchronize()
    pairs = []
    start_wall = time.perf_counter()
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        y = fn()
        b.record()
        del y
        pairs.append((a, b))
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter()-start_wall)*1000/repeats
    ms = [a.elapsed_time(b) for a, b in pairs]
    return {"first_timed_wall_ms": first_timed_ms, "median_ms": statistics.median(ms),
            "p95_ms": sorted(ms)[math.ceil(.95*len(ms))-1], "wall_mean_ms": wall_ms,
            "peak_extra_allocated_mib": max(0,torch.cuda.max_memory_allocated()-before)/2**20,
            "baseline_allocated_mib": before/2**20,
            "baseline_reserved_mib": reserved_before/2**20,
            "peak_extra_reserved_mib": max(0,torch.cuda.max_memory_reserved()-reserved_before)/2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
            "samples_ms": ms}


def trace_kernels(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            y = fn()
            torch.cuda.synchronize()
        del y
        names = sorted({e.name for e in p.events() if str(e.device_type).endswith("CUDA")})
        return {"cuda_kernels": names, "trace_available": bool(names)}
    except Exception as e:
        return {"trace_available": False, "trace_error": str(e)}


def persist(report, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


@torch.inference_mode()
def run(args, ext):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required; CPU self-test is separate")
    torch.cuda.set_device(0)
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    path = args.checkpoint.resolve(strict=True)
    if args.output.resolve() == path or args.output.suffix.lower() != ".json":
        raise ValueError("Report must be a separate JSON file")
    if args.output.exists():
        raise FileExistsError("Choose a new --output; existing report will not be overwritten")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ck = None
    ck_error = None
    limit = None
    try:
        # Explicit CUDA implementation, not registry dispatch to an eager fallback.
        from comfy_kitchen.backends import cuda as ck
        limit = int(ck._AWQ_W4A16_MMA_M_LIMIT)
        if not callable(ck.gemv_awq_w4a16):
            raise RuntimeError("No CUDA AWQ implementation")
    except Exception as e:
        ck, ck_error = None, repr(e)
    try:
        ck_version = importlib.metadata.version("comfy-kitchen")
    except importlib.metadata.PackageNotFoundError:
        ck_version = None
    prop = torch.cuda.get_device_properties(0)
    stat = path.stat()
    report = {"schema": 1, "checkpoint": str(path), "checkpoint_bytes": stat.st_size,
              "checkpoint_mtime_ns": stat.st_mtime_ns,
              "reference_sha256": hashlib.sha256(args.extension.read_bytes()).hexdigest(),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": prop.name, "sm": list(torch.cuda.get_device_capability()),
              "triton": getattr(ext.triton, "__version__", None),
              "comfy_kitchen": ck_version, "ck_import_error": ck_error,
              "ck_cuda_module": getattr(ck, "__file__", None), "ck_mma_limit": limit,
              "ck_route_note": "Route from installed CUDA wrapper constant; profiler names are independent evidence. Small-row threshold 8 from v0.2.41.",
              "arithmetic_cpu": arithmetic_probe(), "warmup": args.warmup,
              "repeats": args.repeats, "rows": "full" if args.full else "screen",
              "status": "running", "cases": []}
    traces = set()
    persist(report, args.output)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as source:
            meta = source.metadata() or {}
            if meta.get("protocol") != PROTOCOL:
                raise ValueError("Not a compatible packed checkpoint")
            manifest = json.loads(meta[FORMAT])
            report["packed_count"] = len(manifest)
            report["format"] = meta.get("fizgig_format")
            report["source_sha256"] = meta.get("source_sha256", meta.get("raw_sha256"))
            for key, screen_rows in DEFAULT_CASES.items():
                if key not in manifest:
                    report["cases"].append({"key": key, "status": "not_in_checkpoint"})
                    continue
                spec = manifest[key]
                shape = tuple(spec["shape"])
                if spec.get("codec") != PROTOCOL or spec.get("group") != 64:
                    raise ValueError("Unexpected codec for " + key)
                n, k = shape
                payload = source.get_tensor(key).to("cuda")
                ext.validate_payload(payload, shape)
                for rows in FULL_ROWS if args.full else screen_rows:
                    # Conservative bound for eager CK int32 unpack and output/reference buffers.
                    free, _ = torch.cuda.mem_get_info()
                    if 14*n*k + 16*rows*(n+k) + 512*2**20 > free:
                        case = {"key":key, "shape":list(shape), "rows":rows,
                                "status":"skipped_memory_headroom", "free_mib":free/2**20}
                        report["cases"].append(case)
                        persist(report, args.output)
                        print(key, rows, case["status"], flush=True)
                        continue
                    x = torch.randn((rows,k),device="cuda",dtype=torch.bfloat16)
                    xr = ext.rotate(x)
                    ref = F.linear(xr, ext.decode(payload,shape))
                    case = {"key":key, "shape":list(shape), "rows":rows, "routes":{},
                            "rotation":measure(lambda:ext.rotate(x),args.warmup,args.repeats)}
                    # Measure equal work excluding common H64, then including it.
                    funcs = {"torch":lambda a:F.linear(a,ext.decode(payload,shape))}
                    if ext.triton is not None:
                        funcs["triton"] = lambda a:F.linear(a,ext.decode_runtime(payload,shape))
                    else:
                        case["routes"]["triton"] = {"status":"unavailable"}
                    if ck is not None:
                        def kitchen(a):
                            q,s,z = awq_args(ext,payload,shape)
                            return ck.gemv_awq_w4a16(a,q,s,z,None,64)
                        funcs["comfy_cuda"] = kitchen
                    else:
                        case["routes"]["comfy_cuda"] = {"status":"unavailable","error":ck_error}
                    for name, fn in funcs.items():
                        label = route(rows,limit) if name == "comfy_cuda" else name + "_decode_bf16_gemm"
                        row = {"route":label}
                        case["routes"][name] = row
                        try:
                            torch.cuda.synchronize()
                            first = time.perf_counter()
                            out = fn(xr)
                            torch.cuda.synchronize()
                            row["first_route_call_wall_ms"] = (time.perf_counter()-first)*1000
                            row["parity"] = errors(out,ref)
                            del out
                            row["gemm_with_decode"] = measure(lambda:fn(xr),args.warmup,args.repeats)
                            row["including_rotation"] = measure(lambda:fn(ext.rotate(x)),args.warmup,args.repeats)
                            if name == "comfy_cuda":
                                row["scale_layout_prep"] = measure(lambda:awq_args(ext,payload,shape),args.warmup,args.repeats)
                            if args.trace and (name,label) not in traces:
                                row["trace"] = trace_kernels(lambda:fn(xr))
                                traces.add((name,label))
                            row["status"] = "measured"
                        except torch.OutOfMemoryError as e:
                            row.update(status="oom",error=str(e))
                            torch.cuda.empty_cache()
                        except Exception as e:
                            row.update(status="error",error=repr(e))
                            traceback.print_exc()
                        print(key, rows, name, label, row.get("status"),
                              row.get("including_rotation",{}).get("median_ms"),
                              row.get("parity"), flush=True)
                    report["cases"].append(case)
                    persist(report,args.output)
                    del ref, xr, x, funcs
                    torch.cuda.empty_cache()
                del payload
                torch.cuda.empty_cache()
        report["status"] = "finished"
    except BaseException as e:
        report["status"] = "interrupted_or_failed"
        report["error"] = repr(e)
        raise
    finally:
        persist(report,args.output)
    print("Report:", args.output.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--output", type=Path, default=Path("int4-cuda-comparison.json"))
    parser.add_argument("--warmup",type=int,default=2)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--trace",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 3:
        parser.error("Require at least one warmup and three repetitions")
    args.extension = (args.extension or find_extension()).resolve(strict=True)
    ext = load_extension(args.extension)
    if args.self_test:
        self_test(ext)
    elif args.checkpoint:
        run(args, ext)
    else:
        parser.error("Use --checkpoint or --self-test")


if __name__ == "__main__":
    main()
