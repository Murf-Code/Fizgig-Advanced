"""Krea 2 cache read admission. Validate each stable file generation once, not each step."""
import os
import torch
from safetensors import safe_open
from fizgig.dataset import compact_text
from fizgig.training.numerical_safety import NumericalError, require_finite_tensors

_VALIDATED = {}
# Krea 2 DiT and its fixed Qwen3-VL encoder configuration (krea2/utils.py).
LATENT_CHANNELS = 16
TEXT_AXES = (12, 2560)

def identity(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

def krea2_path(path):
    return os.fspath(path).endswith("_krea2drv_te.safetensors")

def invalid(path, reason):
    raise NumericalError(f"Krea 2 cache {path}: {reason}. Enable Prepare the cache and rebuild the affected file.")

def text_payload(sd, path, prefix="cond__"):
    h, m = sd.get(prefix+"hidden_states"), sd.get(prefix+"attention_mask")
    if (not torch.is_tensor(h) or h.ndim != 3 or not h.is_floating_point() or min(h.shape) < 1
            or tuple(h.shape[1:]) != TEXT_AXES
            or not torch.is_tensor(m) or m.ndim != 1 or m.dtype != torch.bool
            or m.shape[0] != h.shape[0] or not bool(m.any())):
        invalid(path, "invalid conditioning shape or attention mask")
    require_finite_tensors(sd.items(), f"Krea 2 conditioning {path}")

def latent_payload(sd, path, expected_spatial=None):
    primary = [k for k in sd if k.startswith("latent_") and not k.startswith("latent_control_")]
    if len(primary) != 1:
        invalid(path, "expected exactly one primary latent")
    for k, v in sd.items():
        if k.startswith("latent_"):
            if (v.ndim != 3 or not v.is_floating_point() or min(v.shape) < 1 or v.shape[0] != LATENT_CHANNELS
                    or not k.endswith(f"_{v.shape[-2]}x{v.shape[-1]}")):
                invalid(path, f"invalid latent shape/key {k}")
    if expected_spatial is not None and tuple(sd[primary[0]].shape[-2:]) != tuple(expected_spatial):
        invalid(path, "primary latent does not match dataset bucket size")
    require_finite_tensors(sd.items(), f"Krea 2 latent {path}")

def read(path, *, kind="text", prefix="cond__", expected=None, strict=True, expected_spatial=None):
    """Metadata and tensors come from the same open snapshot. Reject replacement during the read."""
    try:
        before = identity(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            md = f.metadata() or {}
            if kind == "latent":
                sd = {k: f.get_tensor(k) for k in f.keys()}
            else:
                sd = {k: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        if kind == "text":
            sd = compact_text.expand(sd, md)
        check = strict or md.get("architecture") == "krea2drv"
        if check:
            field = "vae_encoder" if kind == "latent" else "text_encoder"
            stamp = md.get(field, "")
            if not stamp.startswith("sha256:") or (expected is not None and stamp != expected):
                invalid(path, f"outdated {field} fingerprint")
            key = (os.fspath(path), kind, prefix, tuple(expected_spatial) if expected_spatial else None)
            if _VALIDATED.get(key) != before:
                if kind == "latent":
                    latent_payload(sd, path, expected_spatial)
                else:
                    text_payload(sd, path, prefix)
        if identity(path) != before:
            invalid(path, "file changed during read")
        if check:
            _VALIDATED[key] = before
        return sd
    except NumericalError:
        raise
    except Exception as exc:
        invalid(path, f"could not read payload ({type(exc).__name__}: {exc})")
