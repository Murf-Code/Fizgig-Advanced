"""Explicit trainer-owned loader for the locked Refined INT4 projection archive.

This module does not override quant.load_base, enable an option, or change
normal INT8 loading. The selected archive contains projections only and
requires the exact original RAW BF16 file for the remaining weights.
"""
import hashlib
import json
import os
import re

import torch
from safetensors import safe_open

from . import refined_int4_runtime as runtime
from .refined_int4_archive import (
    ARCHIVE_PROTOCOL, PAYLOAD_BYTES, PROJECTION_COUNT, verify_refined_archive,
)

MODULES = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo",
           "mlp.up", "mlp.gate", "mlp.down")
ELIGIBLE = frozenset(f"blocks.{i}.{name}.weight" for i in range(28) for name in MODULES)
FORMAT = "fizgig-independent-compact-v2"


def archive_manifest(packed):
    metadata = packed.metadata() or {}
    if metadata.get("protocol") != ARCHIVE_PROTOCOL:
        raise ValueError("Refined INT4 archive protocol mismatch")
    raw_sha = metadata.get("raw_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", raw_sha):
        raise ValueError("Refined INT4 archive missing raw source identity")
    specs = json.loads(metadata.get(FORMAT, "{}"))
    if (not isinstance(specs, dict) or set(specs) != ELIGIBLE
            or set(packed.keys()) != ELIGIBLE or len(specs) != PROJECTION_COUNT):
        raise ValueError("Refined INT4 projection inventory mismatch")
    sizes = []
    for i in range(28):
        layout = {}
        for name in MODULES:
            key = f"blocks.{i}.{name}.weight"
            spec = specs[key]
            shape = spec.get("shape")
            if (spec.get("codec") != ARCHIVE_PROTOCOL or spec.get("group") != 64
                    or not isinstance(shape, list) or len(shape) != 2
                    or any(type(v) is not int or v <= 0 for v in shape)
                    or shape[1] % 64):
                raise ValueError(f"invalid Refined INT4 projection spec: {key}")
            m, n = shape
            size = m*n//2 + 2*m*(n//64)
            if packed.get_slice(key).get_shape() != [size]:
                raise ValueError(f"Refined INT4 payload shape mismatch: {key}")
            sizes.append(size)
            layout[name] = spec
        if i == 0:
            first = layout
        elif layout != first:
            raise ValueError("Refined INT4 block ring layouts differ")
    if sum(sizes) != PAYLOAD_BYTES:
        raise ValueError("Refined INT4 packed byte count mismatch")
    return specs, raw_sha


def check_device(device, dtype=torch.bfloat16):
    """Select the explicit reference backend; live FP16 admission remains separate."""
    if dtype == torch.float16:
        if (torch.device(device).type != "cuda" or not torch.cuda.is_available()
                or torch.version.hip is not None or torch.cuda.get_device_capability(device) < (7, 5)):
            raise RuntimeError("Refined INT4 FP16 reference requires NVIDIA CUDA SM75 or later")
        return "torch_fp16"
    if dtype != torch.bfloat16:
        raise ValueError("Unsupported Refined INT4 execution dtype")
    if (runtime.triton is None or not torch.cuda.is_available()
            or torch.version.hip is not None or torch.cuda.get_device_capability(device)[0] < 8):
        raise RuntimeError("Refined INT4 qualification requires NVIDIA CUDA with BF16 support and Triton")
    return "triton"


@torch.no_grad()
def load_refined_base(driver, raw_path, archive_path, device, blocks_to_swap,
                      *, supports_backward=True, send_only=True):
    """Load only the previously validated training execution configuration.

    Ordinary driver preview/validation loaders must continue to use their
    normal path. This function must be explicitly selected by the trainer.
    """
    from fizgig.families import quant
    from fizgig.krea2.driver import Krea2Driver
    device = torch.device(device)
    swap = int(blocks_to_swap)
    if (not isinstance(driver, Krea2Driver) or device.type != "cuda"
            or not supports_backward
            or not 0 <= swap <= driver.max_blocks_to_swap()
            or (swap and not send_only)):
        raise ValueError("Refined INT4 requires CUDA, Krea 2 training and H2D-only swapping")
    backend = check_device(device, driver.compute_dtype)
    def file_identity(path):
        st = os.stat(path)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    archive_path = os.path.realpath(os.path.expanduser(os.fspath(archive_path)))
    raw_path = os.path.realpath(os.path.expanduser(os.fspath(raw_path)))
    archive_before = file_identity(archive_path)
    raw_before = file_identity(raw_path)
    archive = verify_refined_archive(archive_path)
    if file_identity(archive) != archive_before:
        raise ValueError("Refined INT4 archive changed before loading")
    with safe_open(str(archive), framework="pt", device="cpu") as packed:
        specs, raw_sha = archive_manifest(packed)
        with open(raw_path, "rb") as raw_stream:
            if hashlib.file_digest(raw_stream, "sha256").hexdigest() != raw_sha:
                raise ValueError("Refined INT4 raw source SHA256 mismatch")
        got = driver.stream_dit(raw_path)
        if got is None:
            raise ValueError("Refined INT4 raw streaming loader unavailable")
        model, reader, dtype = got
        targets = dict(quant._targets(model, driver))
        if not ELIGIBLE <= {name + ".weight" for name in targets}:
            raise ValueError("Refined INT4 model targets mismatch")
        with reader as raw:
            keys = set(raw.keys())
            if keys != set(model.state_dict()):
                raise ValueError("Refined INT4 raw model layout mismatch")
            def read(key):
                return raw.get_tensor(key, device=torch.device("cpu"), dtype=dtype)
            rest = {k: read(k) for k in keys if k.rpartition(".")[0] not in targets}
            model.load_state_dict(rest, strict=False, assign=True)
            del rest
            for name, module in targets.items():
                key = name + ".weight"
                if key in specs:
                    if name + ".bias" in keys:
                        module.bias = torch.nn.Parameter(read(name + ".bias"), requires_grad=False)
                    payload = packed.get_tensor(key).clone()
                    runtime.install(module, payload, specs[key], backend=backend)
                    if not swap:
                        module.to(device)
                else:
                    values = {k.rpartition(".")[2]: read(k)
                              for k in (key, name + ".bias") if k in keys}
                    module.load_state_dict(values, strict=True, assign=True)
                    quant._quantize_one(module, driver, "int8", device, "cpu" if swap else None)
            if any(v.is_meta for v in model.state_dict().values()):
                raise ValueError("Refined INT4 incomplete model")
    if file_identity(archive) != archive_before or file_identity(raw_path) != raw_before:
        raise ValueError("Refined INT4 source or archive changed during loading")
    model.eval().requires_grad_(False)
    # Non-packed quantized targets still use the stock INT8 execution path.
    model._int8_quantized = True
    model._refined_int4 = True
    for block in model.blocks:
        runtime.wrap_group(block.attn)
        runtime.wrap_group(block.mlp)
    if swap:
        driver.enable_block_swap(model, swap, device, supports_backward, send_only=True)
        off = getattr(model, "offloader", None)
        if not hasattr(off, "copier"):
            raise RuntimeError("Refined INT4 H2D-only streaming declined; no classic fallback")
        if swap == 26 and (off.S != 28 or off.B != 2):
            raise RuntimeError("Refined INT4 qualification requires the tested 28-master/two-slot ring")
    else:
        quant.move(model, device)
    return model, swap
