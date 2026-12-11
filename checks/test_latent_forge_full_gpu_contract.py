"""CPU contract tests for full GPU qualification inputs; no CUDA claim."""
import pytest
from run_latent_forge_full_gpu import validate_config


def test_full_gpu_config_validates_and_never_chooses_auto():
    c=validate_config({"raw":"model.safetensors","output":"results"})
    assert c["precision"]=="int8" and c["swap"]==26 and c["pixels"]==512
    assert c["cycles"]==1 and c["rank"]==4
    for patch in ({"precision":"auto"},{"precision":"refined_int4"},{"swap":0},
                  {"pixels":1536},{"vram_gib":float("nan")},{"cycles":True},
                  {"block":28},{"rank":64},{"extra":"unsupported"}):
        with pytest.raises(ValueError):
            validate_config({"raw":"model.safetensors","output":"results",**patch})
    q=validate_config({"raw":"raw.safetensors","archive":"refined.safetensors",
                       "output":"results","precision":"refined_int4","resume":"state.safetensors",
                       "pixels":1024,"cycles":3})
    assert q["archive"]=="refined.safetensors" and q["resume"]=="state.safetensors"


def test_no_hardware_is_not_qualified(monkeypatch):
    import torch
    from run_latent_forge_full_gpu import qualify
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="CUDA"):
        qualify({"raw":"missing.safetensors","output":"unused"})


def test_native_mp_grid_and_optional_limit():
    from fizgig.families.launch import train_side
    for mp in (0.25,0.5,0.75,1.0,1.5):
        c=validate_config({"raw":"model","output":"results","pixels":train_side(mp),"rank":16,"alpha":8,"vram_gib":None})
        assert c["pixels"]==train_side(mp) and c["alpha"]==8 and c["vram_gib"] is None
