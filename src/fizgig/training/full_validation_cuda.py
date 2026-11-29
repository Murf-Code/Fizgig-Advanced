"""Standalone GPU diagnostics, executed as ordinary cancellable research queue stages."""
import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

# Same source checkout and interpreter as the trainer.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from torch import nn
from fizgig.training.epoch_safety import TransactionalEMA, restore_all
from fizgig.krea2.offloading import LoRAStreamOffloader
from fizgig.web.full_validation import CASES, verify, prerequisite

DEVICE = torch.device("cuda")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def expect_error(fn, fragment):
    try:
        fn()
    except RuntimeError as exc:
        require(fragment in str(exc), "Unexpected injected exception: " + str(exc))
        return
    raise RuntimeError("Expected failure was not raised: " + fragment)


def ema_checks(checks):
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).to(DEVICE)
    ema = TransactionalEMA(net, .98)
    raw = [p.detach().cpu().clone() for p in ema.params]
    ema.shadow = [s + 1 for s in ema.shadow]
    copy = torch.Tensor.copy_
    for fail_at in (1, 2, 3, 4):
        calls = [0]
        def inject(p, *a, **kw):
            calls[0] += 1
            if calls[0] == fail_at:
                raise RuntimeError("injected install")
            return copy(p, *a, **kw)
        with patch.object(torch.Tensor, "copy_", inject):
            expect_error(ema.swap_in, "injected install")
        ema.assert_raw()
        require(all(torch.equal(p.detach().cpu(), x) for p, x in zip(ema.params, raw)), "EMA rollback mismatch")
    checks["ema_partial_install"] = True
    ema.swap_in()
    expect_error(ema.swap_in, "not verified raw")
    ema.swap_out()
    ema.assert_raw()
    checks["ema_nested"] = True
    ema.swap_in()
    calls = [0]
    def bad_restore(p, *a, **kw):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("injected restore")
        return copy(p, *a, **kw)
    with patch.object(torch.Tensor, "copy_", bad_restore):
        expect_error(ema.swap_out, "boundary restoration failed")
    require(calls[0] == len(raw) and ema.poisoned, "EMA restoration did not fail closed")
    expect_error(ema.update, "not verified raw")
    checks["ema_restore_failure"] = True


def ring_checks(checks):
    # Real offloader, reduced homogeneous frozen Linear stack; no full DiT.
    blocks = [nn.Linear(32, 32, bias=False).requires_grad_(False) for _ in range(6)]
    originals = [m.weight.detach().clone() for m in blocks]
    off = LoRAStreamOffloader("validation", blocks, 6, 6, True, DEVICE,
                              ring_size=2, use_pinned_memory=False)
    off.strict_epoch_safety = True
    off.prepare_block_devices_before_forward(blocks)
    backing = tuple(x.data_ptr() for x in off.ring_flat)
    x = torch.randn(1,32,device=DEVICE)
    def forward(fault=False):
        off.set_forward_only(True)
        off.prepare_block_devices_before_forward(blocks)
        h = x
        with torch.no_grad():
            for i, block in enumerate(blocks):
                off.wait_for_block(i)
                h = block(h)
                if fault and i == 2:
                    raise RuntimeError("injected preview body")
                off.submit_move_blocks_forward(blocks, i)
        return h
    def restore():
        off.set_forward_only(False)
        off.prepare_block_devices_before_forward(blocks)
        off.fence_epoch_ring()
        require(tuple(x.data_ptr() for x in off.ring_flat) == backing, "Ring allocation changed")
        for i, block in enumerate(blocks):
            require(torch.equal(block.weight.detach().cpu(), originals[i]), "Ring content mismatch")
            expected = off.ring_param[off.in_slot.index(i)][0] if i in off.in_slot else off.cpu_master[i][0]
            require(block.weight is expected, "Ring binding mismatch")
    try:
        clean = forward()
        restore()
        expect_error(lambda: forward(True), "injected preview body")
        restore()
        recovered = forward()
        restore()
        require(torch.equal(clean, recovered), "Recovered forward differs")
        # Identical optimizer step from each frozen-stack output.
        def step(h):
            p = nn.Parameter(torch.ones_like(h))
            opt = torch.optim.SGD([p], lr=.01, momentum=.9)
            (p*h).square().mean().backward()
            opt.step()
            return p.detach(), opt.state[p]["momentum_buffer"]
        require(all(torch.equal(a,b) for a,b in zip(step(clean),step(recovered))), "Next update differs")
        checks["ring_body_recovery"] = True
        # Real DMA submission followed by a synthetic exception, not a hardware fault.
        old = off.copier.submit
        def bad_submit(*a, **kw):
            old(*a, **kw)
            off.copier.sync()
            torch.cuda.synchronize()
            raise RuntimeError("injected uncertain transfer")
        with patch.object(off.copier, "submit", bad_submit):
            expect_error(lambda: off._load(2,0), "injected uncertain transfer")
        require(off.epoch_ring_poisoned and off.in_slot[0] is None, "Uncertain transfer retained ownership")
        expect_error(lambda: off._load(0,0), "ownership uncertain")
        expect_error(off.fence_epoch_ring, "ownership uncertain")
        checks["ring_uncertain_copy"] = True
        calls = []
        def broken():
            raise RuntimeError("injected cleanup")
        def boundary_then_update():
            restore_all([("bad", broken), ("other", lambda: calls.append("cleanup"))])
            calls.append("optimizer")
        expect_error(boundary_then_update, "boundary restoration failed")
        require(calls == ["cleanup"], "Optimizer called following failed cleanup")
        checks["cleanup_failure_no_update"] = True
    finally:
        off.remove_hooks()


@torch.no_grad()
def vae_checks(path, checks):
    from fizgig.krea2.vae_loader import load_vae
    vae = load_vae(path, input_channels=3, device=DEVICE, disable_mmap=True)
    vae.eval()
    # Identical fixed synthetic preview-shaped latent for both paths, not training data.
    latent = torch.randn((1, vae.z_dim, 1, 64, 64),
                         generator=torch.Generator().manual_seed(1234), dtype=torch.float32)
    def measure():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated()
    def decode():
        vae.clear_cache()
        return vae.decode_to_pixels(latent.to(DEVICE, torch.bfloat16)).detach().cpu()
    torch.cuda.empty_cache()
    resident = measure()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    a = decode()
    torch.cuda.synchronize()
    resident_seconds = time.perf_counter()-t
    resident_peak = torch.cuda.max_memory_allocated()
    vae.clear_cache()
    vae.to("cpu")
    parked = measure()
    checks["cpu_residency"] = all(p.device.type == "cpu" for p in (*vae.parameters(), *vae.buffers()))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    try:
        vae.to(DEVICE)
        b = decode()
    finally:
        restore_all([("VAE cache", vae.clear_cache), ("VAE CPU", lambda: vae.to("cpu"))])
    torch.cuda.synchronize()
    parked_seconds = time.perf_counter()-t
    parked_peak = torch.cuda.max_memory_allocated()
    checks["same_latent_float"] = bool(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.equal(a,b))
    checks["same_latent_pixels"] = torch.equal((a.float().clamp(0,1)*255).byte(), (b.float().clamp(0,1)*255).byte())
    checks["cpu_residency"] &= all(p.device.type == "cpu" for p in (*vae.parameters(), *vae.buffers()))
    checks["cache_clear"] = all(x is None for name in ("_feat_map", "_enc_feat_map") for x in getattr(vae,name))
    return dict(memory=dict(resident_bytes=resident, parked_bytes=parked,
                            resident_decode_peak=resident_peak, parked_decode_peak=parked_peak),
                resident_seconds=resident_seconds, parked_roundtrip_seconds=parked_seconds,
                max_abs_pixel_difference=float((a.float()-b.float()).abs().max()),
                latent_shape=list(latent.shape), vae_dtype=str(next(vae.parameters()).dtype))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vae")
    args = parser.parse_args()
    require(torch.cuda.is_available(), "CUDA required")
    report = json.loads((args.output.parent/"matrix-geometry-report.json").read_text(encoding="utf-8"))
    problem = prerequisite({r["case"]: r for r in report["runs"]}, args.case)
    if problem:
        raise RuntimeError("ROUND9Q GATE: " + problem)
    torch.manual_seed(42)
    result = dict(version=1,case=args.case,device="cuda",gpu=torch.cuda.get_device_name(),checks={})
    try:
        if args.case == CASES[0]:
            ema_checks(result["checks"])
            ring_checks(result["checks"])
        else:
            require(bool(args.vae), "VAE checkpoint required")
            result.update(vae_checks(args.vae,result["checks"]))
        problem = verify(args.case,result)
        if problem:
            raise RuntimeError(problem)
    finally:
        print("[geometry-full-validation] " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
