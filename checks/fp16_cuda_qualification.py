"""Internal, fail-closed CUDA primitive qualification. Does not certify full models.

Run with the Fizgig environment:
    python checks/fp16_cuda_qualification.py --output fp16-cuda-report.json

The report is bound to the actual CUDA device, installed torch and git revision.
No CPU fallback or skipped case is accepted as GPU qualification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from fizgig.training.execution_precision import (
    LossScaleTransaction, fp16_matmul_fp32_output, resolve_run_execution,
)


def gemm(device):
    a = torch.full((32, 128), 100., dtype=torch.float16, device=device)
    b = torch.full((128, 32), 100., dtype=torch.float16, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        got = fp16_matmul_fp32_output(a, b)
    assert got.dtype == torch.float32 and got.is_cuda
    torch.testing.assert_close(got, a.float() @ b.float(), rtol=0, atol=0)
    assert got.min().item() > torch.finfo(torch.float16).max


def attention(device):
    g = torch.Generator(device="cpu").manual_seed(123)
    inputs = [torch.randn(2, 4, 64, 64, generator=g) for _ in range(3)]
    args = [x.to(device, dtype=torch.float16).requires_grad_() for x in inputs]
    refs = [x.detach().float().requires_grad_() for x in args]
    y = F.scaled_dot_product_attention(*args)
    q, k, v = refs
    target = ((q @ k.transpose(-2, -1)) / 8.).softmax(-1) @ v
    assert y.is_cuda and y.dtype == torch.float16
    torch.testing.assert_close(y.float(), target, rtol=.015, atol=.003)
    dy = torch.randn(y.shape, generator=g).to(device, dtype=torch.float16)
    y.backward(dy)
    target.backward(dy.float())
    for actual, ref in zip(args, refs):
        torch.testing.assert_close(actual.grad.float(), ref.grad, rtol=.03, atol=.005)


def packed_int4(device):
    from fizgig.krea2 import refined_int4_runtime as rt

    g = torch.Generator().manual_seed(53)
    m, n = 64, 128
    codes = torch.randint(0, 16, (m, n), dtype=torch.uint8, generator=g)
    scales = (torch.rand(m, n // 64, generator=g) * .05).bfloat16()
    payload = torch.cat(((codes[:, ::2] | (codes[:, 1::2] << 4)).flatten(),
                         scales.contiguous().view(torch.uint8).flatten()))
    spec = {"codec": rt.NAME, "shape": [m, n], "group": 64}
    w = ((codes.reshape(m, n // 64, 64).float() - 7) *
         scales.float()[..., None]).reshape(m, n).half()
    torch.testing.assert_close(rt.decode_fp16(payload.to(device), spec, 0, m).cpu(),
                               w, rtol=0, atol=0)
    x = torch.randn(23, n, generator=g).half()
    dy = torch.randn(23, m, generator=g).half()
    h, hh = rt.fp16_matrices(torch.device("cpu"))
    expected = F.linear((x.reshape(-1, 64) @ hh).reshape(x.shape), w)
    grad = ((dy.float() @ w.float()).reshape(-1, 64) @ h).reshape(x.shape).half()
    for budget in (0, 256):
        layer = torch.nn.Linear(n, m, bias=False)
        rt.install(layer, payload, spec, backend="torch_fp16")
        layer.to(device)
        z = x.to(device).requires_grad_()
        with rt.replay_scope(budget):
            actual = layer(z)
            actual.backward(dy.to(device))
        torch.testing.assert_close(actual.cpu(), expected, rtol=.005, atol=.005)
        torch.testing.assert_close(z.grad.cpu(), grad, rtol=.005, atol=.005)
        assert layer.weight.grad is None
        assert rt._budget.get() is None


def convrot(device):
    from fizgig.minimax.convrot import ConvRotInt8Linear

    layer = ConvRotInt8Linear(64, 4, rot=1, compute_dtype=torch.float16)
    layer.qdata.fill_(127)
    layer.wscale.fill_(.001)
    layer.to(device)
    x = torch.full((23, 64), 100., dtype=torch.float16, device=device, requires_grad=True)
    y = layer(x)
    q, s = layer.qdata.float(), layer.wscale.float()
    expected = (x.detach().float() @ q.t() * s.flatten()).half()
    torch.testing.assert_close(y, expected, rtol=.002, atol=.002)
    y.float().sum().backward()
    grad = (torch.ones(23, 4, device=device) @ (q * s)).half()
    torch.testing.assert_close(x.grad, grad, rtol=.002, atol=.002)


def int8(device):
    from fizgig.modules.int8_train import _Int8FrozenLinear

    w = torch.full((64, 128), 127, dtype=torch.int8, device=device)
    scale = torch.full((1, 64), .001, device=device)
    x = torch.full((32, 128), 100., dtype=torch.float16, device=device, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = _Int8FrozenLinear.apply(x, w, scale, None)
    expected = (x.detach().float() @ (w.float() * scale.t()).t()).half()
    torch.testing.assert_close(y, expected, rtol=.003, atol=.003)
    y.backward(torch.ones_like(y))
    grad = (torch.ones_like(y).float() @ (w.float() * scale.t())).half()
    torch.testing.assert_close(x.grad, grad, rtol=.003, atol=.003)


def optimizer_transaction(device):
    p = torch.nn.Parameter(torch.ones(4, 4, device=device))
    opt = torch.optim.AdamW([p], lr=.001)
    tx = LossScaleTransaction(device, init_scale=128., growth_interval=2)
    def backward():
        with torch.autocast("cuda", dtype=torch.float16):
            y = p @ torch.eye(4, device=device)
        tx.scale_loss(y.float().square().mean()).backward()
    backward()
    p.grad[0, 0] = float("inf")
    assert not tx.prepare(opt) and not opt.state and p.grad is None
    assert torch.equal(p, torch.ones_like(p))
    assert tx.scaler.get_scale() == 64.
    backward()
    assert tx.prepare(opt)
    opt.step()
    tx.finish()
    opt.zero_grad(set_to_none=True)
    state = tx.state_dict()
    restored = LossScaleTransaction(device, init_scale=1.)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert torch.isfinite(p).all() and not torch.equal(p, torch.ones_like(p))


def krea_native_fp8(device):
    from fizgig.krea2.fp8_optimization_utils import apply_fp8_monkey_patch
    model = torch.nn.Sequential(torch.nn.Linear(64, 32, bias=False)).requires_grad_(False)
    w = torch.full((32, 64), 448.).to(torch.float8_e4m3fn)
    scale = torch.full((32, 1), 1e-9)
    state = {"0.weight": w, "0.scale_weight": scale}
    apply_fp8_monkey_patch(model, state, compute_dtype=torch.float16)
    model.load_state_dict(state, assign=True)
    model.to(device)
    x = torch.full((23, 64), 100., dtype=torch.float16, device=device, requires_grad=True)
    y = model(x)
    ref = (w.float() * scale).half().to(device)
    torch.testing.assert_close(y, F.linear(x, ref), rtol=.002, atol=1e-6)
    assert (y > 0).all()
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(y) @ ref, rtol=.002, atol=1e-6)


def krea_nf4(device):
    from bitsandbytes.functional import dequantize_nf4
    from fizgig.modules.nf4 import apply_nf4_quantization
    model = torch.nn.Sequential(torch.nn.Linear(128, 64, bias=False)).half().requires_grad_(False).to(device)
    count = apply_nf4_quantization(model, target_keys=("0",), compute_device=device, compute_dtype=torch.float16)
    assert count == 1 and model[0].weight.numel() == 0
    x = torch.randn(23, 128, device=device, dtype=torch.float16, requires_grad=True)
    y = model(x)
    w = dequantize_nf4(model[0]._nf4_packed, model[0]._nf4_state).half()
    torch.testing.assert_close(y, F.linear(x, w), rtol=.002, atol=.002)
    y.backward(torch.ones_like(y))
    torch.testing.assert_close(x.grad, torch.ones_like(y) @ w, rtol=.002, atol=.002)
    assert torch.isfinite(x.grad).all()


def optimizer_case(kind):
    """Actual CUDA dispatch for every selectable built-in optimizer.

    Missing dependencies are failures, not silently omitted tests. This
    tests native update kernels and scaling, not paged memory pressure.
    """
    def run(device):
        from fizgig.families.lora import _LoraLowp
        from fizgig.training.optimizers import create_optimizer
        from fizgig.training.optimizer_metadata import PAIR_OPTIMIZERS

        gen = torch.Generator(device="cpu").manual_seed(21)
        ps = [torch.nn.Parameter((torch.randn(shape, generator=gen) * .025).to(device))
              for shape in ((64, 128), (128, 64))]
        pairs = [tuple(ps)]
        args = "compile=False" if kind in ("polora", "polaris_me") else ""
        lr = 1. if kind in ("prodigy", "prodigyplus") else .02 if kind in PAIR_OPTIMIZERS else .00025
        opt, label = create_optimizer(kind, pairs if kind in PAIR_OPTIMIZERS else ps, lr, args)
        assert "fallback" not in label.lower()
        tx = LossScaleTransaction(device, init_scale=16.)
        x = torch.randn(32, 128, generator=gen).to(device, torch.float16)
        initial = [p.detach().clone() for p in ps]
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            y = _LoraLowp.apply(x, *ps, 1.)
            tx.scale_loss(y.float().square().mean()).backward()
            if step == 1:
                before = [p.detach().clone() for p in ps]
                ps[0].grad[0, 0] = float("inf")
                assert not tx.prepare(opt)
                assert all(torch.equal(p, old) for p, old in zip(ps, before))
                continue
            assert tx.prepare(opt)
            opt.step()
            tx.finish()
            assert all(torch.isfinite(p).all() for p in ps)
        assert tx.committed_updates == 3 and tx.overflow_updates == 1
        assert any(not torch.equal(p, old) for p, old in zip(ps, initial))
    return run


CASES = {
    "fp16_fp32_output_gemm": gemm,
    "attention_forward_backward": attention,
    "refined_int4_forward_backward": packed_int4,
    "convrot_int8_forward_backward": convrot,
    "int8_forward_backward": int8,
    "amp_optimizer_transaction": optimizer_transaction,
    "krea_native_fp8_forward_backward": krea_native_fp8,
    "krea_nf4_forward_backward": krea_nf4,
}

from fizgig.training.optimizer_metadata import _CATALOG
CASES.update({f"optimizer_{name}": optimizer_case(name) for name in _CATALOG})


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args(argv)
    report = {"scope": "CUDA primitives only; not full training qualification",
              "git_revision": git_revision(), "platform": platform.platform(),
              "python": sys.version, "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "cases": {}, "passed": False}
    try:
        device = torch.device("cuda", args.device)
        resolve_run_execution("fp16", device, qualification_run=True)
        torch.cuda.set_device(device)
        report["device"] = torch.cuda.get_device_name(device)
        report["compute_capability"] = list(torch.cuda.get_device_capability(device))
        report["vram_bytes"] = torch.cuda.get_device_properties(device).total_memory
        for name, fn in CASES.items():
            started = time.perf_counter()
            result = {"passed": False}
            report["cases"][name] = result
            try:
                torch.cuda.reset_peak_memory_stats(device)
                fn(device)
                torch.cuda.synchronize(device)
                result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                result["passed"] = True
            except Exception:
                result["error"] = traceback.format_exc()
            finally:
                result["seconds"] = time.perf_counter() - started
            print(f"{name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
        report["passed"] = bool(report["git_revision"]) and all(
            r["passed"] for r in report["cases"].values())
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
