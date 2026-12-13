"""Shared execution precision primitives, independent of checkpoint storage.

FP16 remains an experimental backend until each family and update path is
qualified. Do not infer training support solely from the GPU capability.
"""
from dataclasses import dataclass
import torch

EXECUTION_CHOICES = ("auto", "bf16", "fp16")


@dataclass(frozen=True)
class ExecutionPolicy:
    requested: str
    resolved: str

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


def normalize_execution_precision(value):
    value = str(value or "auto").strip().lower()
    if value not in EXECUTION_CHOICES:
        raise ValueError(f"Unknown execution precision: {value!r}")
    return value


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
            return torch.mm(a, b, out_dtype=torch.float32)
        return a.float() @ b.float()


def rescale_int_accumulator(acc, a_scale, w_scale, dtype):
    """Do not cast large INT32 dot products into FP16 before dequantization."""
    if dtype == torch.float16:
        return (acc.float() * a_scale.float() * w_scale.float()).to(dtype)
    return acc.to(dtype) * a_scale.to(dtype) * w_scale.to(dtype)
