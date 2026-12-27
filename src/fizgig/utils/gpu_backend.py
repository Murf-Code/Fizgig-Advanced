"""Select the PyTorch backend for NVIDIA CUDA, AMD ROCm (HIP) or Apple MPS.

ROCm builds expose ``torch.cuda`` (HIP backend) just like CUDA builds do,
so most device code works unchanged — but feature probes (fp8, cuDNN SDPA,
bitsandbytes wheels) need to know which stack is underneath.
"""

from __future__ import annotations

import functools
import os
import sys


def mps_requested() -> bool:
    """Safe to call from the browser server before PyTorch is imported."""
    return sys.platform == "darwin" or os.environ.get("FIZGIG_GPU_BACKEND") == "mps"


def default_device(*, allow_cpu=False) -> str:
    """Select the accelerator in the worker. Never silently train on CPU."""
    if mps_requested():
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable. Use native arm64 Python 3.12 on an Apple Silicon Mac "
                               "with macOS 14 or later and rerun install_fizgig.py.")
        return "mps"
    if allow_cpu:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
    return "cuda"  # ROCm also uses PyTorch's cuda device type.


def is_rocm_build(torch_module=None) -> bool:
    """Identify the compiled backend even before a device is available."""
    if torch_module is None:
        try:
            import torch as torch_module
        except Exception:
            return False
    version = getattr(torch_module, "version", None)
    return bool(getattr(version, "rocm", None) or getattr(version, "hip", None)
                or "+rocm" in str(getattr(torch_module, "__version__", "")).lower())


@functools.lru_cache(maxsize=1)
def is_rocm() -> bool:
    try:
        import torch
        return is_rocm_build(torch) and torch.cuda.is_available()
    except Exception:
        return False


def pin_rocm_device() -> None:
    """AMD PCs with built-in graphics listed first (#186, #342): Launch Fizgig AMD.bat puts the graphics card's index
    in HIP_VISIBLE_DEVICES so only that card is visible. Some ROCm builds on Windows ignore it - torch still lists
    both, and "cuda" then means the built-in graphics (gfx1036 on a Ryzen 7000), whose kernels the card's PyTorch
    doesn't carry ("invalid kernel file"). When that happens, make the chosen card the current device, so every
    "cuda" tensor lands on it. When the variable worked (one device left), nothing changes."""
    import os
    want = (os.environ.get("HIP_VISIBLE_DEVICES") or "").strip()
    unset = not any((os.environ.get(k) or "").strip()
                    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
    if not want.isdigit() and not unset:
        return
    try:
        import torch
        if not is_rocm():
            return
        n = torch.cuda.device_count()
        if unset:
            # nothing picked a card (#342: the launcher's pick never ran): pick it here by the launcher's rule
            idx = training_device(n)
            if idx:
                torch.cuda.set_device(idx)
                import sys
                print(f"[AMD-ROCm] nothing set HIP_VISIBLE_DEVICES: using device {idx}, "
                      f"{torch.cuda.get_device_name(idx)} (built-in graphics skipped)", file=sys.stderr, flush=True)
            return
        idx = int(want)
        if n > 1 and idx < n:
            torch.cuda.set_device(idx)
            import sys
            # stderr: this runs as fizgig is imported, before any logging is set up; the console and run logs show it
            print(f"[AMD-ROCm] HIP_VISIBLE_DEVICES={idx} was not applied by this ROCm build ({n} devices listed): "
                  f"using device {idx}, {torch.cuda.get_device_name(idx)}", file=sys.stderr, flush=True)
    except Exception:
        pass


def training_device(n) -> int:
    """The device to train on among n: not built-in graphics, the most VRAM of the rest (src/install/pick_gpu.py's
    rule, which the launcher runs); 0 when there's one device or every one is built in."""
    import torch
    if n < 2:
        return 0
    devs = []
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        built_in = bool(getattr(p, "is_integrated", False)) or (getattr(p, "name", "") or "").strip() == \
            "AMD Radeon(TM) Graphics"
        devs.append((i, int(getattr(p, "total_memory", 0)), built_in))
    cards = [d for d in devs if not d[2]] or devs
    return max(cards, key=lambda d: d[1])[0]


def report_rocm_devices() -> None:
    """One line per process on AMD (#342), on stderr so a stage's line lands in its run log: the variables that pick
    the card, the devices this process sees, and the one "cuda" means here."""
    import os
    import sys
    env = " ".join(f"{k}={os.environ.get(k) or '-'}"
                   for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
    try:
        import torch
        if not is_rocm():
            return
        n = torch.cuda.device_count()
        cur = torch.cuda.current_device()
        names = ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(n))
        print(f"[AMD-ROCm] {env} - {n} device{'s' if n != 1 else ''} ({names}); using {cur}, "
              f"{torch.cuda.get_device_name(cur)}", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[AMD-ROCm] {env} - couldn't list the devices: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def miopen_switch() -> None:
    """Optional AMD workaround (#389): FIZGIG_MIOPEN=0 disables MIOpen convolutions.

    ROCm exposes this through torch.backends.cudnn.enabled. Leave unchanged
    unless explicitly requested. Called only on AMD/ROCm launches from
    fizgig.__init__, never on the standard NVIDIA CUDA path.
    """
    import os
    import sys
    if os.environ.get("FIZGIG_MIOPEN") != "0":
        return
    try:
        import torch
    except ImportError:
        return
    if not is_rocm_build(torch):
        return  # Even a mistaken AMD launcher must not disable NVIDIA cuDNN.
    torch.backends.cudnn.enabled = False
    print("[AMD-ROCm] FIZGIG_MIOPEN=0 - MIOpen disabled for convolutions",
          file=sys.stderr, flush=True)


def fix_rocm_sdpa_masks() -> None:
    """ROCm's fused attention kernel attends wrongly when the mask broadcasts over the queries - the usual key-padding
    mask, [B, 1, 1, S]: measured on an MI350X (torch 2.14 / ROCm 10.1) against the math kernel, max error 0.1-0.2 at
    2560+ tokens (an RTX 5090: 6e-4), which turned LoKR training to NaN and changed renders above 512 px (#341, #343).
    The same mask expanded over the queries ([B, 1, L, S], a view: no memory) is right (6e-4). So on ROCm every
    scaled_dot_product_attention call gets its query-broadcast mask expanded first. Every family is covered: they all
    call it through torch.nn.functional. No-op on NVIDIA, and installed once."""
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return
    if not is_rocm_build(torch) or getattr(F.scaled_dot_product_attention, "_fizgig_rocm", False):
        return
    orig = F.scaled_dot_product_attention

    def scaled_dot_product_attention(query, key, value, attn_mask=None, *args, **kwargs):
        if (attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == 1
                and query.dim() >= 2 and query.shape[-2] > 1):
            attn_mask = attn_mask.expand(*attn_mask.shape[:-2], query.shape[-2], attn_mask.shape[-1])
        return orig(query, key, value, attn_mask, *args, **kwargs)

    scaled_dot_product_attention._fizgig_rocm = True
    scaled_dot_product_attention.__doc__ = orig.__doc__
    F.scaled_dot_product_attention = scaled_dot_product_attention


def backend_label() -> str:
    if mps_requested():
        return "MPS"
    return "ROCm" if is_rocm() else "CUDA"
