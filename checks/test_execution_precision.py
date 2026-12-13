"""CPU reference tests; these do not qualify an actual FP16 training run."""
import pytest
import torch

from fizgig.training.execution_precision import (
    bf16_bits_to_fp32, fp16_matmul_fp32_output,
    rescale_int_accumulator, resolve_execution_precision,
)


def test_policy():
    caps = dict(native_bf16=True, fp16_available=True, fp16_qualified=True)
    assert resolve_execution_precision("auto", **caps).dtype == torch.bfloat16
    forced = resolve_execution_precision("fp16", **caps)
    assert forced.dtype == torch.float16 and forced.needs_loss_scaling
    assert forced.adapter_dtype == torch.float32
    caps["native_bf16"] = False
    assert resolve_execution_precision("auto", **caps).resolved == "fp16"
    with pytest.raises(RuntimeError):
        resolve_execution_precision("bf16", **caps)
    caps["fp16_qualified"] = False
    with pytest.raises(RuntimeError):
        resolve_execution_precision("auto", **caps)
    with pytest.raises(ValueError):
        resolve_execution_precision("int4", **caps)


def test_bf16_raw_bits():
    raw = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    ref = raw.view(torch.bfloat16).float()
    got = bf16_bits_to_fp32(raw)
    # All non-NaN values, including infinities and signed zeros.
    keep = ~torch.isnan(ref)
    assert torch.equal(got[keep].view(torch.int32), ref[keep].view(torch.int32))
    assert torch.equal(torch.isnan(got), torch.isnan(ref))


def test_fp16_output_overflow_avoidance():
    a = torch.full((2, 16), 100., dtype=torch.float16)
    b = torch.full((16, 2), 100., dtype=torch.float16)
    assert not torch.isfinite(a @ b).all()
    got = fp16_matmul_fp32_output(a, b)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.full((2, 2), 160000.))


def test_int8_rescale_before_fp16_cast():
    acc = torch.tensor([[100000, -100000]], dtype=torch.int32)
    a = torch.tensor([[0.001]])
    w = torch.tensor([[0.1, 0.1]])
    assert torch.equal(rescale_int_accumulator(acc, a, w, torch.float16),
                       torch.tensor([[10., -10.]], dtype=torch.float16))
    assert torch.equal(rescale_int_accumulator(acc, a, w, torch.bfloat16),
                       acc.bfloat16() * a.bfloat16() * w.bfloat16())
