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


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("holdout", [False, True])
def test_execution_cache_namespace_blueprints(tmp_path, explicit, holdout):
    import argparse
    from pathlib import Path
    from fizgig.dataset.config import BlueprintGenerator, ConfigSanitizer
    from fizgig.execution_preferences import execution_cache_directory

    images = str(tmp_path / "images")
    cache = str(tmp_path / "cache") if explicit else None
    entry = {"image_directory": images}
    if explicit:
        entry["cache_directory"] = cache
    config = {"general": {}, "datasets": [entry]}
    generator = BlueprintGenerator(ConfigSanitizer())

    def params(**runtime):
        return generator.generate(
            config, argparse.Namespace(), architecture="krea2drv",
            holdout_only=holdout, **runtime
        ).dataset_group.datasets[0].params

    legacy = params()
    bf16 = params(execution_precision="bf16")
    fp16 = params(execution_precision="fp16")
    assert legacy.cache_directory == bf16.cache_directory == cache
    assert Path(fp16.cache_directory) == Path(cache or images) / "_fizgig_fp16_v1"
    assert fp16.image_directory == bf16.image_directory == images
    assert fp16.holdout_only == bf16.holdout_only == holdout
    assert config["datasets"][0] == entry
    with pytest.raises(ValueError, match="resolved"):
        execution_cache_directory(cache, images, "auto")
    with pytest.raises(ValueError, match="dataset directory"):
        execution_cache_directory(None, None, "fp16")


def test_internal_fp16_qualification_is_explicit_and_cuda_only(monkeypatch):
    from fizgig.training.execution_precision import resolve_run_execution

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert resolve_run_execution("auto", "cuda").resolved == "bf16"
    assert resolve_run_execution("bf16", "cuda").resolved == "bf16"
    with pytest.raises(RuntimeError, match="qualification"):
        resolve_run_execution("fp16", "cuda")
    assert resolve_run_execution("fp16", "cuda", qualification_run=True).resolved == "fp16"
    for request in ("auto", "bf16"):
        with pytest.raises(ValueError, match="explicit"):
            resolve_run_execution(request, "cuda", qualification_run=True)
    with pytest.raises(RuntimeError, match="SM75"):
        resolve_run_execution("fp16", "cpu", qualification_run=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    with pytest.raises(RuntimeError, match="SM75"):
        resolve_run_execution("fp16", "cuda", qualification_run=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(torch.version, "hip", "mock")
    with pytest.raises(RuntimeError, match="NVIDIA"):
        resolve_run_execution("fp16", "cuda", qualification_run=True)


def test_resume_execution_uses_checkpoint_not_unresolved_preference():
    from fizgig.execution_preferences import resume_execution_precision

    assert resume_execution_precision("auto", {}) == "bf16"
    assert resume_execution_precision("auto", {"execution_precision": "fp16"}) == "fp16"
    assert resume_execution_precision("fp16", {"execution_precision": "fp16"}) == "fp16"
    with pytest.raises(ValueError, match="Resume checkpoint uses BF16"):
        resume_execution_precision("fp16", {})
    with pytest.raises(ValueError, match="Resume checkpoint uses FP16"):
        resume_execution_precision("bf16", {"execution_precision": "fp16"})
    for invalid in ("auto", None, "int8"):
        with pytest.raises(ValueError, match="invalid execution precision"):
            resume_execution_precision("auto", {"execution_precision": invalid})


def test_tiled_fp32_gemm_fallback_preserves_large_intermediate_and_odd_shapes(monkeypatch):
    from fizgig.training.execution_precision import _cuda_fp16_mm_fp32, _fp32_mm_tiled

    a = torch.full((7, 129), 100., dtype=torch.float16)
    b = torch.full((129, 11), 100., dtype=torch.float16)
    expected = a.float() @ b.float()
    assert torch.equal(_fp32_mm_tiled(a, b, scratch_bytes=2048), expected)

    def unsupported(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "mm", unsupported)
    got = _cuda_fp16_mm_fp32(a, b)
    assert got.dtype == torch.float32
    assert torch.equal(got, expected)
    assert got.min() > torch.finfo(torch.float16).max

    def oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "mm", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        _cuda_fp16_mm_fp32(a, b)


def test_internal_desktop_opt_in_is_process_local(monkeypatch):
    from fizgig.execution_preferences import internal_fp16_enabled, launch_execution_args, require_live_execution

    monkeypatch.delenv("FIZGIG_INTERNAL_FP16", raising=False)
    assert not internal_fp16_enabled()
    assert launch_execution_args("auto") == []
    assert launch_execution_args("bf16") == ["--execution_precision", "bf16"]
    with pytest.raises(RuntimeError, match="qualification"):
        launch_execution_args("fp16")
    monkeypatch.setenv("FIZGIG_INTERNAL_FP16", "true")
    assert not internal_fp16_enabled()
    monkeypatch.setenv("FIZGIG_INTERNAL_FP16", "1")
    assert internal_fp16_enabled()
    assert launch_execution_args("fp16") == [
        "--execution_precision", "fp16", "--fp16_qualification_run"
    ]
    assert launch_execution_args("auto") == []
    assert launch_execution_args("bf16") == ["--execution_precision", "bf16"]
    # The ordinary direct CLI still has a distinct admission contract.
    with pytest.raises(RuntimeError, match="qualification"):
        require_live_execution("fp16")
