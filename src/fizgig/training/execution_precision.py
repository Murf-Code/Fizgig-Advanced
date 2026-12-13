"""Shared execution precision primitives, independent of checkpoint storage.

FP16 remains an experimental backend until each family and update path is
qualified. Do not infer training support solely from the GPU capability.
"""
from dataclasses import dataclass
import torch

from fizgig.execution_preferences import EXECUTION_CHOICES, normalize_execution_precision


@dataclass(frozen=True)
class ExecutionPolicy:
    requested: str
    resolved: str

    def __post_init__(self):
        if self.requested not in EXECUTION_CHOICES or self.resolved not in ("bf16", "fp16"):
            raise ValueError("Invalid execution precision policy")
        if self.requested != "auto" and self.requested != self.resolved:
            raise ValueError("Forced execution precision cannot change")

    @property
    def dtype(self):
        return torch.float16 if self.resolved == "fp16" else torch.bfloat16

    @property
    def needs_loss_scaling(self):
        return self.resolved == "fp16"

    @property
    def adapter_dtype(self):
        return torch.float32

    def autocast(self, device):
        return torch.autocast(torch.device(device).type, dtype=self.dtype)


def resolve_execution_precision(requested, *, native_bf16, fp16_available,
                                fp16_qualified=False):
    """Pure capability/qualification decision. Never silently switch a forced mode.

    A CUDA architecture check alone does not establish kernel or model support.
    Callers supply the actual capability and end-to-end qualification results.
    """
    requested = normalize_execution_precision(requested)
    if requested == "auto":
        if native_bf16:
            return ExecutionPolicy(requested, "bf16")
        requested_mode = "fp16"
    else:
        requested_mode = requested
    if requested_mode == "bf16":
        if not native_bf16:
            raise RuntimeError("Native BF16 execution is unavailable on this device")
    elif not fp16_available or not fp16_qualified:
        raise RuntimeError("FP16 execution is not available or qualified for this workload")
    return ExecutionPolicy(requested, requested_mode)



def resolve_run_execution(requested, device, *, qualification_run=False):
    """Resolve the production contract or an explicit internal CUDA experiment.

    Production admission stays closed to FP16. The research-only CLI route
    lets internal operators collect real evidence without marking a workload
    qualified or enabling FP16 in Preferences/queue launches.
    """
    from fizgig.execution_preferences import require_live_execution

    if not qualification_run:
        return ExecutionPolicy(require_live_execution(requested), "bf16")
    requested = normalize_execution_precision(requested)
    if requested != "fp16":
        raise ValueError("Internal FP16 qualification requires explicit FP16 execution")
    device = torch.device(device)
    if (device.type != "cuda" or not torch.cuda.is_available()
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(device) < (7, 5)):
        raise RuntimeError("Internal FP16 qualification requires NVIDIA CUDA SM75 or later")
    return ExecutionPolicy("fp16", "fp16")


def bf16_bits_to_fp32(bits):
    """Interpret BF16 scale bits without requiring native BF16 arithmetic."""
    if bits.dtype != torch.int16:
        raise TypeError("Expected signed 16-bit raw BF16 bits")
    return (bits.to(torch.int32) << 16).view(torch.float32)


def fp16_matmul_fp32_output(a, b):
    """FP16 matrix operands, FP32 output (not an FP16 result cast afterwards).

    CUDA support must be qualified on the actual installed torch/cuBLAS build.
    CPU is a correctness reference, not an acceleration backend.
    """
    if a.dtype != torch.float16 or b.dtype != torch.float16 or a.device != b.device:
        raise ValueError("Expected same-device FP16 operands")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Expected two matrices")
    with torch.autocast(a.device.type, enabled=False):
        if a.is_cuda:
            return _cuda_fp16_mm_fp32(a, b)
        return a.float() @ b.float()


def _fp32_mm_tiled(a, b, *, scratch_bytes=32 * 2**20):
    """Correctness fallback with bounded FP32 operand copies.

    The FP32 result is unavoidable. Tile both output axes, including the
    full contracted dimension, so no intermediate is rounded to FP16.
    """
    if scratch_bytes <= 0:
        raise ValueError("GEMM scratch budget must be positive")
    m, k = a.shape
    _, n = b.shape
    if m == 0 or n == 0 or k == 0:
        return a.float() @ b.float()
    # Bound the operand casts and output tile, except the irreducible
    # single row/column when K alone exceeds the budget.
    import math
    side = max(1, min(1024, scratch_bytes // (12 * max(k, 1)), math.isqrt(scratch_bytes // 12)))
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    for i in range(0, m, side):
        aa = a[i:i + side].float()
        for j in range(0, n, side):
            out[i:i + side, j:j + side] = aa @ b[:, j:j + side].float()
    return out


def _cuda_fp16_mm_fp32(a, b):
    """Prefer CUDA FP32-output GEMM; handle only unsupported API/kernel.

    Older torch/cuBLAS builds can lack out_dtype on a supported FP16 GPU.
    Do not mistake OOM, illegal access or other execution faults for this.
    """
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, NotImplementedError):
        pass
    except RuntimeError as exc:
        msg = str(exc).lower()
        if not any(x in msg for x in ("not implemented", "not supported", "cublas_status_not_supported")):
            raise
    import logging
    logging.getLogger(__name__).debug("FP32-output CUDA GEMM unavailable; using tiled FP32 reference")
    return _fp32_mm_tiled(a, b)


def rescale_int_accumulator(acc, a_scale, w_scale, dtype):
    """Do not cast large INT32 dot products into FP16 before dequantization."""
    if dtype == torch.float16:
        return (acc.float() * a_scale.float() * w_scale.float()).to(dtype)
    return acc.to(dtype) * a_scale.to(dtype) * w_scale.to(dtype)


DEFAULT_EXECUTION_POLICY = ExecutionPolicy("auto", "bf16")


class LossScaleTransaction:
    """One accumulation window, with an explicit finite-gradient commit boundary.

    Uses public torch.amp.GradScaler APIs. Ordinary and manual/replay backward
    share the same scale. The caller performs any clipping/scoring/optimizer
    step only after prepare() returns True, and calls finish() after the step.
    No optimizer/EMA/scheduler mutation on an overflow. Do not use with
    optimizer-in-backward hooks, which cannot provide atomic overflow handling.
    """
    def __init__(self, device, *, init_scale=4096., growth_interval=2000):
        self.scaler = torch.amp.GradScaler(torch.device(device).type,
            init_scale=init_scale, growth_interval=growth_interval)
        self._phase = "idle"
        self.committed_updates = 0
        self.overflow_updates = 0

    def scale_loss(self, loss):
        if self._phase not in ("idle", "accumulating"):
            raise RuntimeError("Previous scaled update has not been settled")
        scaled = self.scaler.scale(loss)
        self._phase = "accumulating"
        return scaled

    def replay_scale(self, detached_loss):
        # Initialize GradScaler on the actual loss device without adding a
        # second backward or applying the scale to per-image coefficients.
        self.scale_loss(detached_loss.detach())
        return self.scaler.get_scale()

    def prepare(self, optimizer):
        if self._phase != "accumulating":
            raise RuntimeError("No accumulated scaled loss")
        params = [p for g in optimizer.param_groups for p in g["params"]
                  if p.grad is not None]
        if not params:
            raise RuntimeError("No gradients for scaled optimizer update")
        if any(p.dtype != torch.float32 or p.grad.dtype != torch.float32 for p in params):
            raise ValueError("FP16 compatibility requires FP32 master gradients")
        self.scaler.unscale_(optimizer)
        # Group flags by device. GradScaler has recorded nonfinite flags in
        # unscale_(), but its internals are deliberately not used here.
        flags = {}
        for p in params:
            g = p.grad.coalesce().values() if p.grad.is_sparse else p.grad
            flags.setdefault(g.device, []).append(torch.isfinite(g).all())
        finite = all(bool(torch.stack(v).all()) for v in flags.values())
        if not finite:
            self.scaler.update()
            optimizer.zero_grad(set_to_none=True)
            self.overflow_updates += 1
            self._phase = "idle"
            return False
        self._phase = "prepared"
        return True

    def finish(self):
        if self._phase != "prepared":
            raise RuntimeError("No prepared optimizer update")
        self.scaler.update()
        self.committed_updates += 1
        self._phase = "idle"

    def state_dict(self):
        if self._phase != "idle":
            raise RuntimeError("Cannot checkpoint an unsettled loss-scale window")
        return {**self.scaler.state_dict(), "committed_updates": self.committed_updates,
                "overflow_updates": self.overflow_updates}

    def load_state_dict(self, state):
        if self._phase != "idle":
            raise RuntimeError("Cannot restore an unsettled loss-scale window")
        if not state:
            raise ValueError("Missing FP16 scaler state")
        state = dict(state)
        committed = state.pop("committed_updates", 0)
        overflow = state.pop("overflow_updates", 0)
        if any(type(n) is not int or n < 0 for n in (committed, overflow)):
            raise ValueError("Invalid FP16 update counters")
        self.scaler.load_state_dict(state)
        self.committed_updates, self.overflow_updates = committed, overflow
