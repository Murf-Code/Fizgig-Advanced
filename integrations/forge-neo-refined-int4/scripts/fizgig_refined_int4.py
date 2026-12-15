"""Experimental Forge Neo loader and standalone exporter for Fizgig Refined INT4.

No Forge source edits; ordinary checkpoints use the original loader.
Experimental inference, compact conversion, and online LoRA patching.
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

PROTOCOL = "q4-nibble-execution-v2"
FORMAT = "fizgig-independent-compact-v2"
STANDALONE = "fizgig-krea2-refined-int4-standalone-v1"
CONVERTED = "fizgig-krea2-h64-int4-converted-v1"
CONVERSION_METHOD = "h64-group64-weight-mse-scale-search-v1"
COMPACT_METHOD = "h64-group64-weight-mse-scale-search-compact-v2"
EXTRA_LINEAR = re.compile(r"^(?:txtfusion\.(?:layerwise_blocks|refiner_blocks)\.\d+\.(?:attn\.(?:wq|wk|wv|gate|wo)|mlp\.(?:up|gate|down))|tmlp\.(?:0|2)|txtmlp\.(?:1|3)|tproj\.1|first|last\.linear)\.weight$")
CONVERT_LOCK = __import__("threading").Lock()
ARCHIVE_SHA = "80364891a77bb0f0b8b2bf563eeedbf333644bbe0036df6349a3dee4054df251"
RAW_SHA = "f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7"
MODULES = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo",
           "mlp.up", "mlp.gate", "mlp.down")
KEYS = frozenset(f"blocks.{i}.{m}.weight" for i in range(28) for m in MODULES)
SHAPE_SUFFIX = ".fizgig_int4_shape"


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def projection_keys(layers):
    if type(layers) is not int or not 1 <= layers <= 128:
        raise ValueError("Invalid Krea 2 block count")
    return frozenset(f"blocks.{i}.{m}.weight" for i in range(layers) for m in MODULES)


def infer_projection_keys(keys):
    blocks = {int(m.group(1)) for k in keys
              if (m := re.match(r"^blocks\.(\d+)\.", k))}
    if not blocks or blocks != set(range(len(blocks))):
        raise ValueError("Krea 2 blocks must be contiguous from zero")
    expected = projection_keys(len(blocks))
    if not expected <= set(keys):
        raise ValueError("Incomplete Krea 2 projection inventory")
    return expected


def check_specs(specs, expected=KEYS, locked=True):
    if not isinstance(specs, dict) or set(specs) != expected:
        raise ValueError("Refined INT4 projection inventory mismatch")
    for key, spec in specs.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid Refined INT4 spec: {key}")
        shape = spec.get("shape")
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(v) is not int or v <= 0 for v in shape)
                or shape[1] % 64 or spec.get("codec") != PROTOCOL
                or spec.get("group") != 64):
            raise ValueError(f"Invalid Refined INT4 spec: {key}")
    if locked and sum(m*n//2 + 2*m*(n//64) for m, n in
           (s["shape"] for s in specs.values())) != 6457393152:
        raise ValueError("Unexpected packed projection size")


def parts(payload, shape):
    m, n = shape
    cut = m*n//2
    if (m <= 0 or n <= 0 or n % 64 or payload.dtype != torch.uint8
            or payload.ndim != 1 or not payload.is_contiguous()
            or payload.numel() != cut + 2*m*(n//64)):
        raise ValueError("Invalid Refined INT4 packed tensor")
    return payload[:cut].reshape(m, n//2), payload[cut:].view(torch.bfloat16).reshape(m, n//64)


def validate_payload(payload, shape):
    _, scales = parts(payload, shape)
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid packed scale values")


def decode(payload, shape):
    m, n = shape
    q, scale = parts(payload, shape)
    codes = torch.stack((q & 15, q >> 4), dim=-1).reshape(m, n//64, 64)
    return ((codes.bfloat16() - 7) * scale[:, :, None]).reshape(m, n)


from functools import lru_cache


@lru_cache(maxsize=4)
def hadamard(device):
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / 8).to(device=device, dtype=torch.bfloat16)


def rotate(x):
    return (x.reshape(-1, 64) @ hadamard(x.device)).reshape(x.shape)


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _decode_kernel(P, S, O, N: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0)*B + tl.arange(0, B)
        valid = i < N
        byte = tl.load(P+i//2, valid, other=0).to(tl.int32)
        code = ((byte >> ((i%2)*4)) & 15)-7
        scale = tl.load(S+i//64, valid, other=0).to(tl.float32)
        tl.store(O+i, (code.to(tl.float32)*scale).to(tl.bfloat16), valid)


def decode_runtime(payload, shape):
    if payload.is_cuda and triton is not None:
        q, scale = parts(payload, shape)
        out = torch.empty(shape, device=payload.device, dtype=torch.bfloat16)
        _decode_kernel[(triton.cdiv(out.numel(), 1024),)](q, scale, out, out.numel(), 1024)
        return out
    return decode(payload, shape)


def packed_linear(x, payload, shape, bias=None):
    # A single projection is decoded at a time. No persistent dense weight cache.
    # BF16 arithmetic matches the selected Fizgig base projection path.
    dtype = x.dtype
    with torch.autocast(x.device.type, enabled=False):
        y = F.linear(rotate(x.bfloat16()), decode_runtime(payload, shape))
        if bias is not None:
            y = y + bias.bfloat16()
    return y.to(dtype)


def reserve_temporary(output):
    # Separate CLI processes never write the same temporary file.
    fd, name = tempfile.mkstemp(prefix=output.name+".", suffix=".partial", dir=output.parent)
    os.close(fd)
    return Path(name)


def export_standalone(raw_path, archive_path, output):
    raw_path, archive_path, output = map(Path, (raw_path, archive_path, output))
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Output must be a new .safetensors file")
    if sha256(raw_path) != RAW_SHA or sha256(archive_path) != ARCHIVE_SHA:
        raise ValueError("Expected locked Krea 2 RAW and Refined INT4 source files")
    temporary = reserve_temporary(output)
    created = True
    try:
        with safe_open(str(raw_path), framework="pt", device="cpu") as raw, \
             safe_open(str(archive_path), framework="pt", device="cpu") as archive:
            meta = archive.metadata() or {}
            if meta.get("protocol") != PROTOCOL or meta.get("raw_sha256") != RAW_SHA:
                raise ValueError("Archive identity mismatch")
            specs = json.loads(meta[FORMAT])
            check_specs(specs)
            if set(archive.keys()) != KEYS or not KEYS <= set(raw.keys()):
                raise ValueError("Source tensor inventory mismatch")
            tensors = {}
            for key in raw.keys():
                if key in KEYS:
                    shape = specs[key]["shape"]
                    if list(raw.get_slice(key).get_shape()) != shape:
                        raise ValueError(f"RAW shape mismatch: {key}")
                    tensor = archive.get_tensor(key)
                    validate_payload(tensor, shape)
                else:
                    tensor = raw.get_tensor(key)
                tensors[key] = tensor
            created = True
            save_file(tensors, str(temporary), metadata={
                "fizgig_format": STANDALONE, "protocol": PROTOCOL,
                "raw_sha256": RAW_SHA, "archive_sha256": ARCHIVE_SHA,
                FORMAT: json.dumps(specs, separators=(",", ":")),
            })
        if sha256(raw_path) != RAW_SHA or sha256(archive_path) != ARCHIVE_SHA:
            raise ValueError("Locked source changed during export")
        # Refuse a concurrent destination rather than overwrite an existing model.
        os.link(temporary, output)
        temporary.unlink()
        created = False
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    print(f"Standalone DiT: {output} ({output.stat().st_size:,} bytes)")


@lru_cache(maxsize=8)
def convrot_hadamard(group, device):
    # Comfy-Kitchen regular Hadamard, NOT the Sylvester H64 used by Fizgig.
    if group not in (4, 16, 64, 256, 1024):
        raise ValueError(f"Unsupported ConvRot group size: {group}")
    h4 = torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],
                      dtype=torch.float32, device=device)
    h = h4
    while h.shape[0] < group:
        h = torch.kron(h, h4)
    return h / group**.5


def source_rotation(config, shape):
    params = config.get("params") or {}
    enabled = config.get("convrot", params.get("convrot", False))
    if type(enabled) is not bool:
        raise ValueError("ConvRot flag must be boolean")
    if "convrot" in config and "convrot" in params and config["convrot"] != params["convrot"]:
        raise ValueError("Conflicting ConvRot metadata")
    if not enabled:
        return None
    if config.get("format") != "int8_tensorwise":
        raise ValueError("Only tensorwise/per-row INT8 ConvRot is supported")
    group = config.get("convrot_groupsize", params.get("convrot_groupsize", 256))
    if type(group) is not int or group not in (4,16,64,256,1024) or len(shape) != 2 or shape[1]%group:
        raise ValueError(f"Invalid ConvRot group size {group} for {shape}")
    if ("convrot" in config and "convrot" in params and config["convrot"] != params["convrot"]) or (
            "convrot_groupsize" in config and "convrot_groupsize" in params and
            config["convrot_groupsize"] != params["convrot_groupsize"]):
        raise ValueError("Conflicting ConvRot metadata")
    return group


def undo_convrot(weight, group):
    if group is None:
        return weight
    return (weight.reshape(-1, group) @ convrot_hadamard(group, weight.device)).reshape(weight.shape)


def quantize_projection(weight, rows=128, device="cpu", source_group=None):
    """H64 groupwise INT4 with deterministic, local weight-MSE refinement.

    This is format-compatible with the locked archive, NOT its calibrated
    activation-aware refinement algorithm. Only one chunk is on the compute device.
    """
    if weight.ndim != 2 or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Converter requires floating-point decoded projection weights")
    m, n = weight.shape
    if not m or not n or n % 64 or rows < 1:
        raise ValueError("Projection must have positive dimensions, K divisible by 64")
    device = torch.device(device)
    h = hadamard(device).float()
    payload = torch.empty(m*n//2 + 2*m*(n//64), dtype=torch.uint8)
    qout, sout = parts(payload, (m, n))
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        for start in range(0, m, rows):
            end = min(start + rows, m)
            w = weight[start:end].to(device=device, dtype=torch.float32)
            if not torch.isfinite(w).all():
                raise ValueError("Non-finite source projection")
            w = undo_convrot(w, source_group)
            rot = w.reshape(-1, 64) @ h
            rot = rot.reshape(end-start, n//64, 64)
            base = torch.maximum(rot.amax(-1)/8, -rot.amin(-1)/7)
            base = torch.where(base > 0, base, torch.ones_like(base))
            best_err = torch.full_like(base, float("inf"))
            best_code = torch.zeros_like(rot, dtype=torch.uint8)
            best_scale = torch.zeros_like(base, dtype=torch.bfloat16)
            for ratio in (1.0, .98, .95, .92, .89, .86, .83, .80, .75, .70, 1.03, 1.08):
                scale = (base * ratio).bfloat16()
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                code = torch.round(rot / scale.float().unsqueeze(-1)).clamp(-7, 8)
                # Score the actual BF16 decoder's reconstructed values.
                decoded = (code.bfloat16() * scale.unsqueeze(-1)).float()
                err = (decoded - rot).square().sum(-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, scale, best_scale)
                best_code = torch.where(better.unsqueeze(-1), (code + 7).to(torch.uint8), best_code)
            if not torch.isfinite(best_err).all():
                raise ValueError("INT4 reconstruction error is non-finite")
            codes = best_code.reshape(end-start, n)
            qout[start:end].copy_((codes[:, ::2] | (codes[:, 1::2] << 4)).cpu())
            sout[start:end].copy_(best_scale.cpu())
    return payload


FP8_DTYPES = tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n))
FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SCALE_SUFFIXES = (".weight_scale", ".scale_weight", ".input_scale", ".scale_input", ".comfy_quant")


def source_inventory(source):
    names = list(source.keys())
    prefix = "model.diffusion_model."
    if any(k.startswith(prefix) for k in names):
        if not all(k.startswith(prefix) for k in names):
            raise ValueError("Use a DiT-only checkpoint, not a bundled pipeline")
        mapping = {k[len(prefix):]: k for k in names}
    else:
        mapping = {k: k for k in names}
    for required in ("first.weight", "txtfusion.projector.weight",
                     "txtfusion.layerwise_blocks.0.prenorm.scale", "last.linear.weight"):
        if required not in mapping:
            raise ValueError(f"Not a native Krea 2 DiT: missing {required}")
    meta = source.metadata() or {}
    if meta.get("fizgig_format") or any(k.endswith(SHAPE_SUFFIX) for k in mapping):
        raise ValueError("Already converted source")
    configs = {}
    def record(name, config):
        if name in configs and configs[name] != config:
            raise ValueError(f"Conflicting quantization metadata: {name}")
        configs[name] = config
    if "_quantization_metadata" in meta:
        obj = json.loads(meta["_quantization_metadata"])
        if not isinstance(obj, dict) or not isinstance(obj.get("layers"), dict):
            raise ValueError("Malformed quantization metadata")
        for name, config in obj["layers"].items():
            name = name.removeprefix(prefix)
            record(name.removesuffix(".weight"), config)
    for k, v in mapping.items():
        if k.endswith(".comfy_quant"):
            record(k.removesuffix(".comfy_quant"), json.loads(source.get_tensor(v).numpy().tobytes()))
    for name, config in configs.items():
        if not isinstance(config, dict):
            raise ValueError(f"Malformed quantization metadata: {name}")
        fmt = config.get("format")
        params = config.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"Malformed quantization parameters: {name}")
        if fmt not in ("float8_e4m3fn", "float8_e5m2", "int8_tensorwise"):
            raise ValueError(f"Unsupported source quantization {fmt} at {name}")
        if name + ".weight" not in mapping:
            raise ValueError(f"Missing weight for quantization metadata: {name}")
        source_rotation(config, source.get_slice(mapping[name+".weight"]).get_shape())
    expected = infer_projection_keys(mapping)
    return mapping, expected, configs


def scale_for(source, mapping, name, shape):
    candidates = [name + suffix for suffix in (".weight_scale", ".scale_weight")
                  if name + suffix in mapping]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous scales: {name}")
    if not candidates:
        return None
    scale = source.get_tensor(mapping[candidates[0]]).float()
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"Invalid source scale: {name}")
    if scale.numel() == 1:
        return scale.reshape(())
    if len(shape) == 2 and tuple(scale.shape) in ((shape[0],), (shape[0], 1)):
        return scale.reshape(shape[0], 1)
    raise ValueError(f"Unsupported scale shape at {name}: {tuple(scale.shape)}")


def read_source_tensor(source, mapping, configs, key, *, restore_rotation=True):
    t = source.get_tensor(mapping[key])
    name = key.removesuffix(".weight")
    scale = scale_for(source, mapping, name, t.shape) if key.endswith(".weight") else None
    config = configs.get(name, {}) if key.endswith(".weight") else {}
    fmt = config.get("format")
    if t.dtype in FLOAT_DTYPES:
        if scale is not None or fmt:
            raise ValueError(f"Unexpected scale/quant metadata on floating tensor: {key}")
        return t
    if t.dtype in FP8_DTYPES or t.dtype == torch.int8:
        if not key.endswith(".weight") or t.ndim != 2:
            raise ValueError(f"Unsupported quantized non-matrix: {key}")
        if t.dtype == torch.int8 and (scale is None or fmt not in (None, "int8_tensorwise")):
            raise ValueError(f"INT8 requires explicit scalar or per-row scale: {key}")
        if t.dtype in FP8_DTYPES and fmt not in (None, str(t.dtype).removeprefix("torch.")):
            raise ValueError(f"FP8 dtype/metadata mismatch: {key}")
        if fmt and scale is None:
            raise ValueError(f"Missing explicit quantization scale: {key}")
        if t.dtype in FP8_DTYPES and scale is None and (name+".input_scale" in mapping or name+".scale_input" in mapping):
            raise ValueError(f"Activation scale without weight scale: {key}")
        # Source reconstruction uses FP32; the converter scores the BF16 decoder.
        dense = t.float() if scale is None else t.float()*scale
        return undo_convrot(dense, source_rotation(config, t.shape)) if restore_rotation else dense
    raise ValueError(f"Unsupported source tensor dtype {t.dtype}: {key}")


def data_keys(mapping):
    for k in mapping:
        if k == "scaled_fp8":
            continue
        if k.endswith(SCALE_SUFFIXES):
            name = k.rsplit(".", 1)[0]
            if name+".weight" not in mapping:
                raise ValueError(f"Orphan quantization tensor: {k}")
            continue
        yield k


def plan_source(source, compact=True):
    mapping, expected, configs = source_inventory(source)
    specs, size, dtypes = {}, 0, set()
    for key in data_keys(mapping):
        sl = source.get_slice(mapping[key])
        shape = sl.get_shape()
        dtype = sl.get_dtype()
        dtypes.add(dtype)
        if dtype not in ("F16", "BF16", "F32", "F8_E4M3", "F8_E5M2", "I8"):
            raise ValueError(f"Unsupported tensor {key}: {dtype}")
        pack = key in expected or (compact and EXTRA_LINEAR.fullmatch(key) and len(shape) == 2 and shape[1]%64 == 0)
        if pack:
            if len(shape) != 2 or min(shape) <= 0 or shape[1]%64:
                raise ValueError(f"Invalid projection shape: {key}: {shape}")
            specs[key] = {"shape": list(shape), "codec": PROTOCOL, "group": 64}
            size += shape[0]*shape[1]*17//32
        else:
            size += __import__("math").prod(shape)*(4 if dtype == "F32" else 2)
        # Validate metadata without materializing every source matrix.
        name = key.removesuffix(".weight")
        config = configs.get(name, {})
        fmt = config.get("format")
        group = source_rotation(config, shape)
        if group is not None:
            if dtype != "I8":
                raise ValueError(f"ConvRot requires INT8 source: {key}")
            dtypes.add(f"INT8 ConvRot H{group}")
        scale = scale_for(source, mapping, name, shape) if key.endswith(".weight") else None
        if dtype == "I8" and (scale is None or fmt not in (None, "int8_tensorwise")):
            raise ValueError(f"INT8 requires explicit scalar or per-row scale: {key}")
        if dtype in ("F8_E4M3", "F8_E5M2"):
            actual_format = "float8_e4m3fn" if dtype == "F8_E4M3" else "float8_e5m2"
            if fmt not in (None, actual_format):
                raise ValueError(f"FP8 dtype/metadata mismatch: {key}")
            if scale is None and (fmt or name+".input_scale" in mapping or name+".scale_input" in mapping):
                raise ValueError(f"Missing FP8 weight scale: {key}")
        if dtype in ("F16", "BF16", "F32") and (scale is not None or fmt or name+".input_scale" in mapping or name+".scale_input" in mapping):
            raise ValueError(f"Unexpected scale on floating-point weight: {key}")
        if dtype in ("F8_E4M3", "F8_E5M2", "I8") and (not key.endswith(".weight") or len(shape) != 2):
            raise ValueError(f"Unsupported quantized non-matrix: {key}")
    check_specs(specs, set(specs), locked=False)
    if not expected <= set(specs):
        raise ValueError("Incomplete packed projection inventory")
    return mapping, specs, configs, size, sorted(dtypes)


def validate_forge_inventory(source, mapping):
    """Preflight exact upstream architecture on meta, without allocating weights."""
    from backend import loader
    from backend.nn.krea import SingleStreamDiT
    import huggingface_guess
    logical = {key: torch.empty(source.get_slice(mapping[key]).get_shape(),
                                dtype=torch.bfloat16, device="meta")
               for key in data_keys(mapping)}
    guess = huggingface_guess.guess(loader.preprocess_state_dict(logical))
    if "Krea-2" not in guess.huggingface_repo:
        raise ValueError("Source does not identify as Forge Krea 2")
    with torch.device("meta"):
        model = SingleStreamDiT(**guess.unet_config)
    expected = model.state_dict()
    if set(expected) != set(logical):
        missing = sorted(set(expected)-set(logical))[:5]
        extra = sorted(set(logical)-set(expected))[:5]
        raise ValueError(f"Forge architecture inventory mismatch: missing={missing}, unexpected={extra}")
    for key, tensor in expected.items():
        if tensor.shape != logical[key].shape:
            raise ValueError(f"Forge architecture shape mismatch: {key}: expected {tuple(tensor.shape)}, got {tuple(logical[key].shape)}")


def inspect_source(path, compact=True, *, forge_preflight=False):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        mapping, specs, _, size, dtypes = plan_source(source, compact)
        if forge_preflight:
            validate_forge_inventory(source, mapping)
    summary = (f"Source precision: {', '.join(dtypes)} | Packed matrices: {len(specs)} | "
               f"Estimated complete DiT: {size/1e9:.3f} GB ({size/2**30:.3f} GiB). " +
               ("Forge architecture inventory verified." if forge_preflight else
                "Full architecture compatibility requires strict Forge loading."))
    print(summary)
    return size, summary


def convert_finetune(path, output, rows=128, device="cpu", compact=True, progress=None, *, forge_preflight=False):
    path, output = Path(path), Path(output)
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Output must be a new .safetensors file")
    if path.resolve() == output.resolve():
        raise ValueError("Cannot overwrite source checkpoint")
    estimate, summary = inspect_source(path, compact, forge_preflight=forge_preflight)
    import shutil
    if shutil.disk_usage(output.parent).free < estimate + 1024*1024:
        raise ValueError("Not enough disk space for the standalone checkpoint")
    identity = sha256(path)
    temporary = reserve_temporary(output)
    created = True
    try:
        with safe_open(str(path), framework="pt", device="cpu") as source:
            mapping, specs, configs, _, _ = plan_source(source, compact)
            if forge_preflight:
                validate_forge_inventory(source, mapping)
            tensors = {}
            done = 0
            for key in data_keys(mapping):
                t = read_source_tensor(source, mapping, configs, key, restore_rotation=key not in specs)
                if key in specs:
                    group = source_rotation(configs.get(key.removesuffix(".weight"), {}), t.shape)
                    tensors[key] = quantize_projection(t, rows, device, source_group=group)
                    done += 1
                    message = f"INT4 {done}/{len(specs)} {key}"
                    print(message, flush=True)
                    if progress is not None:
                        try:
                            progress(done/len(specs)*.95, desc=message)
                        except Exception:
                            # Forge can invoke extension callbacks without a live
                            # Gradio progress tracker. UI telemetry must never
                            # abort an otherwise valid checkpoint conversion.
                            print("[Fizgig INT4] Browser progress unavailable; continuing with console progress.", flush=True)
                            traceback.print_exc()
                            progress = None
                else:
                    # Quantized non-packed matrices are reconstructed in BF16.
                    tensors[key] = t.bfloat16() if source.get_slice(mapping[key]).get_dtype() in ("F8_E4M3", "F8_E5M2", "I8") else t
                    if not torch.isfinite(tensors[key]).all():
                        raise ValueError(f"Non-finite remaining tensor: {key}")
            print("[Fizgig INT4] Writing standalone checkpoint...", flush=True)
            created = True
            save_file(tensors, str(temporary), metadata={
                "fizgig_format": CONVERTED, "protocol": PROTOCOL,
                "source_sha256": identity,
                "conversion_method": COMPACT_METHOD if compact else CONVERSION_METHOD,
                FORMAT: json.dumps(specs, separators=(",", ":")),
            })
        print("[Fizgig INT4] Verifying source identity before publication...", flush=True)
        if sha256(path) != identity:
            raise ValueError("Source changed during conversion")
        os.link(temporary, output)
        temporary.unlink()
        created = False
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    message = f"Converted DiT: {output} ({output.stat().st_size/1e9:.3f} GB)"
    print(message)
    return message


def load_standalone(path, loader):
    """Return None for every checkpoint that does not opt into our format."""
    if not str(path).lower().endswith((".safetensors", ".sft")):
        return None
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        fmt = metadata.get("fizgig_format")
        if fmt not in (STANDALONE, CONVERTED):
            if fmt:
                raise ValueError("Unknown Fizgig checkpoint format")
            if metadata.get("protocol") == PROTOCOL:
                raise ValueError("Projection-only archive: export the standalone DiT first")
            return None
        if metadata.get("protocol") != PROTOCOL:
            raise ValueError("Unknown INT4 codec")
        if fmt == STANDALONE:
            if metadata.get("raw_sha256") != RAW_SHA or metadata.get("archive_sha256") != ARCHIVE_SHA:
                raise ValueError("Unknown locked Refined INT4 source identity")
            expected = KEYS
        else:
            if (metadata.get("conversion_method") not in (CONVERSION_METHOD, COMPACT_METHOD)
                    or not re.fullmatch(r"[0-9a-f]{64}", metadata.get("source_sha256", ""))):
                raise ValueError("Invalid converted checkpoint provenance")
            expected = infer_projection_keys(source.keys())
        specs = json.loads(metadata[FORMAT])
        if not isinstance(specs, dict):
            raise ValueError("Invalid packed matrix manifest")
        if fmt == CONVERTED and metadata.get("conversion_method") == COMPACT_METHOD:
            if not expected <= set(specs) or any(k not in expected and not EXTRA_LINEAR.fullmatch(k) for k in specs):
                raise ValueError("Invalid compact matrix inventory")
            expected = set(specs)
        check_specs(specs, expected, locked=fmt == STANDALONE)
        if not expected <= set(source.keys()):
            raise ValueError("Incomplete standalone checkpoint")
        sd = {key: source.get_tensor(key) for key in source.keys()}
    if any(key.endswith(SHAPE_SUFFIX) for key in sd):
        raise ValueError("Unexpected reserved tensor key")
    logical = dict(sd)
    for key, spec in specs.items():
        shape = spec["shape"]
        validate_payload(sd[key], shape)
        # Forge's model detection only needs logical shapes, not decoded matrices.
        logical[key] = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        sd[key + SHAPE_SUFFIX] = torch.tensor(shape, dtype=torch.int64)
    import huggingface_guess
    guess = huggingface_guess.guess(loader.preprocess_state_dict(logical))
    if "Krea-2" not in guess.huggingface_repo:
        raise ValueError("Refined INT4 checkpoint must identify as Krea 2")
    return loader.preprocess_state_dict(sd), metadata, guess


def additive_lora_terms(functions, shape):
    """Return standard unmodified 2D LoRA factors, or None for generic patches."""
    result = []
    for fn in functions:
        patches = getattr(fn, "patch", None)
        if not isinstance(patches, (list, tuple)) or len(patches) != 1:
            return None
        p = patches[0]
        if len(p) != 5:
            return None
        strength, adapter, strength_model, offset, transform = p
        if (type(adapter).__name__ != "LoRAAdapter" or
                not type(adapter).__module__.endswith(".weight_adapter.lora") or
                strength_model != 1.0 or offset is not None or transform is not None):
            return None
        weights = getattr(adapter, "weights", ())
        if len(weights) != 6 or any(v is not None for v in weights[3:]):
            return None
        up, down, alpha = weights[:3]
        if (up.ndim != 2 or down.ndim != 2 or down.shape[0] < 1 or
                up.shape != (shape[0], down.shape[0]) or down.shape[1] != shape[1]):
            raise ValueError("Standard LoRA factor shape does not match packed matrix")
        coefficient = float(strength)*(float(alpha)/down.shape[0] if alpha is not None else 1.)
        if not __import__("math").isfinite(coefficient):
            raise ValueError("Non-finite LoRA strength")
        result.append((up, down, coefficient))
    return result


class PackedLinear(torch.nn.Module):
    parameters_manual_cast = True

    def __init__(self, original, payload, shape):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        if tuple(shape) != (self.out_features, self.in_features):
            raise ValueError("Packed module logical dimensions mismatch")
        parts(payload, shape)
        self.weight = torch.nn.Parameter(payload, requires_grad=False)
        self.bias = original.bias
        self.logical_shape = tuple(shape)
        self.weight_function = []
        self.bias_function = []

    def forward(self, x):
        # Device transfer preserves uint8. Never cast packed bytes to float.
        weight = self.weight.to(device=x.device)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        for fn in self.bias_function:
            if bias is None:
                raise ValueError("Cannot patch a missing bias")
            bias = fn(bias.clone())
        if not self.weight_function:
            return packed_linear(x, weight, self.logical_shape, bias)
        terms = additive_lora_terms(self.weight_function, self.logical_shape)
        if terms is not None:
            y = packed_linear(x, weight, self.logical_shape, bias)
            for up, down, coefficient in terms:
                if coefficient:
                    y = y + (F.linear(F.linear(x, down.to(device=x.device, dtype=x.dtype)),
                                      up.to(device=x.device, dtype=x.dtype))*coefficient)
            return y
        # Forge's online patch functions operate in original coordinates.
        # Decode only this matrix; never store a merged dense parameter.
        dense = decode_runtime(weight, self.logical_shape)
        dense = (dense.reshape(-1, 64).float() @ hadamard(x.device).float()).reshape(self.logical_shape)
        for fn in self.weight_function:
            dense = fn(dense)
            if tuple(dense.shape) != self.logical_shape:
                raise ValueError("LoRA changed the packed matrix logical shape")
        return F.linear(x, dense.to(x.dtype), bias)


def build_transformer(guess, state_dict, *, _test_cpu=False):
    from backend import memory_management
    from backend.operations import using_forge_operations
    from backend.nn.krea import SingleStreamDiT

    config = guess.unet_config.copy()
    load_device = memory_management.get_torch_device()
    if not _test_cpu and (load_device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Experimental Refined INT4 loader requires NVIDIA CUDA BF16")
    sd = dict(state_dict)
    markers = {k[:-len(SHAPE_SUFFIX)] for k in sd if k.endswith(SHAPE_SUFFIX)}
    required = projection_keys(config.get("layers", 28))
    if not required <= markers or any(k not in required and not EXTRA_LINEAR.fullmatch(k) for k in markers):
        raise ValueError("Refined INT4 transformer projection inventory mismatch")
    # Match the upstream transformer loader's reset of the operation mode.
    from backend.args import dynamic_args
    dynamic_args.ops = None
    # Build on meta and assign packed/ordinary weights directly from CPU.
    with torch.device("meta"):
        with using_forge_operations(device=torch.device("meta"), dtype=torch.bfloat16,
                                    manual_cast_enabled=True):
            model = SingleStreamDiT(**config)
    for key in sorted(markers):
        shape = sd.pop(key + SHAPE_SUFFIX).tolist()
        name = key.removesuffix(".weight")
        parent, _, child = name.rpartition(".")
        parent = model.get_submodule(parent)
        original = getattr(parent, child)
        setattr(parent, child, PackedLinear(original, sd[key], shape))
    model.load_state_dict(sd, strict=True, assign=True)
    if any(x.is_meta for x in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Refined INT4 model contains uninitialized tensors")
    model.requires_grad_(False).eval()
    model.config = config
    model.storage_dtype = torch.bfloat16
    model.computation_dtype = torch.bfloat16
    model.load_device = load_device
    model.initial_device = torch.device("cpu")
    model.offload_device = memory_management.unet_offload_device()
    return model


def install():
    from backend import loader
    from backend.patcher.base import ModelPatcher
    if getattr(loader, "_fizgig_refined_int4_v1", False):
        return
    original_load = loader._load_unet
    original_component = loader.load_huggingface_component
    original_add = ModelPatcher.add_patches
    original_patch = ModelPatcher.patch_weight_to_device
    original_memory = ModelPatcher.memory_required
    original_unpatch = ModelPatcher.unpatch_model
    # Fail early on unsupported Forge versions, before installing any hook.
    for fn in (original_load, original_component, original_add, original_patch, original_memory, original_unpatch):
        if not callable(fn):
            raise RuntimeError("Unsupported Forge Neo loader interface")

    def load(path):
        result = load_standalone(path, loader)
        return original_load(path) if result is None else result

    def component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if isinstance(state_dict, dict) and any(k.endswith(SHAPE_SUFFIX) for k in state_dict):
            if cls_name != "Krea2Transformer2DModel":
                raise ValueError("Refined INT4 marker in unsupported component")
            return build_transformer(guess, state_dict)
        return original_component(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    def packed_module(model, key):
        name, _, attr = key.rpartition(".")
        if attr != "weight" or not name:
            return None
        try:
            module = model.get_submodule(name)
        except AttributeError:
            return None
        if isinstance(module, PackedLinear) or (hasattr(module, "logical_shape")
                and getattr(module, "weight", None) is not None and module.weight.dtype == torch.uint8):
            return module
        return None

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0, *, filename=None, online_mode=None):
        if not any(hasattr(m, "logical_shape") and getattr(m, "weight", None) is not None
                   and m.weight.dtype == torch.uint8 for m in self.model.modules()):
            return original_add(self, patches, strength_patch, strength_model, filename=filename, online_mode=online_mode)
        # Force the supported Forge online path for this model. The ordinary
        # patcher will manage wrappers on load, unload and clone.
        return original_add(self, patches, strength_patch, strength_model, filename=filename, online_mode=True)

    def patch_weight(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        module = packed_module(self.model, key)
        if module is not None:
            if key in self.patches or force_cast or return_weight:
                raise RuntimeError("Packed INT4 cannot be destructively merged or exported; use online LoRA")
            return module.weight
        return original_patch(self, key, device_to, inplace_update, return_weight, force_cast)

    def memory_required(self, input_shape):
        original = original_memory(self, input_shape)
        packed = [m for m in self.model.modules()
                  if hasattr(m, "logical_shape") and getattr(m, "weight", None) is not None
                  and m.weight.dtype == torch.uint8]
        if not packed:
            return original
        largest = max(m.logical_shape[0]*m.logical_shape[1] for m in packed)
        generic_online = any(additive_lora_terms(fns, module.logical_shape) is None
                             for key, fns in self.weight_wrapper_patches.items()
                             if (module := packed_module(self.model, key)) is not None)
        factor = 16 if generic_online else 8
        return original + largest*factor

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        result = original_unpatch(self, device_to=device_to, unpatch_weights=unpatch_weights)
        if unpatch_weights:
            # Forge only clears wrapper functions on low-VRAM unload. The
            # fully resident packed model must also forget old adapters.
            modules = list(self.model.modules())
            if any(hasattr(m, "logical_shape") and getattr(m, "weight", None) is not None and m.weight.dtype == torch.uint8 for m in modules):
                for m in modules:
                    if hasattr(m, "weight_function"):
                        m.weight_function = []
                    if hasattr(m, "bias_function"):
                        m.bias_function = []
        return result

    loader._load_unet = load
    loader.load_huggingface_component = component
    ModelPatcher.add_patches = add_patches
    ModelPatcher.patch_weight_to_device = patch_weight
    ModelPatcher.memory_required = memory_required
    ModelPatcher.unpatch_model = unpatch_model
    loader._fizgig_refined_int4_v1 = True
    print("[Fizgig Refined INT4] Experimental Forge Neo compact loader installed (online patches)")


def register_ui():
    from modules import script_callbacks, sd_models
    import gradio as gr

    def checkpoints():
        sd_models.list_models()
        return [info.title for info in sd_models.checkpoints_list.values()
                if info.filename.lower().endswith(".safetensors")]

    def resolve(title):
        info = sd_models.checkpoints_list.get(title)
        if info is None or not info.filename.lower().endswith(".safetensors"):
            raise ValueError("Select a listed safetensors checkpoint")
        return Path(info.filename)

    def inspect(title, compact):
        try:
            return inspect_source(resolve(title), compact, forge_preflight=True)[1]
        except Exception as exc:
            traceback.print_exc()
            return f"Inspection failed: {type(exc).__name__}: {exc}"

    def convert(title, compact, progress=gr.Progress()):
        if not CONVERT_LOCK.acquire(blocking=False):
            return "A conversion is already running."
        try:
            from backend import memory_management
            from modules.call_queue import queue_lock
            path = resolve(title)
            output = path.with_name(path.stem + ("-h64-int4-compact" if compact else "-h64-int4") + ".safetensors")
            # Release Forge models before allocating conversion workspace.
            with queue_lock:
                memory_management.unload_all_models()
                memory_management.soft_empty_cache()
                device = "cuda" if torch.cuda.is_available() and torch.version.hip is None else "cpu"
                message = convert_finetune(path, output, device=device, compact=compact, progress=progress, forge_preflight=True)
                sd_models.list_models()
            return message + "\nRefresh the Forge checkpoint dropdown, select the new model, and generate."
        except Exception as exc:
            print("[Fizgig INT4] Conversion callback failed:", flush=True)
            traceback.print_exc()
            return f"Conversion failed: {type(exc).__name__}: {exc}. See Forge console for the full traceback."
        finally:
            CONVERT_LOCK.release()

    def tab():
        with gr.Blocks() as block:
            gr.Markdown("### Fizgig INT4 converter (experimental)\nStandalone Krea 2 DiT. Source checkpoint stays unchanged.")
            source = gr.Dropdown(choices=checkpoints(), label="Source checkpoint")
            refresh = gr.Button("Refresh checkpoints")
            compact = gr.Checkbox(value=True, label="Compact (compress eligible remaining large matrices)")
            status = gr.Textbox(label="Precision / estimated size / status", interactive=False, lines=4)
            inspect_button = gr.Button("Inspect model")
            convert_button = gr.Button("Convert to INT4", variant="primary")
            refresh.click(lambda: gr.update(choices=checkpoints()), outputs=source)
            source.change(inspect, inputs=[source, compact], outputs=status)
            compact.change(inspect, inputs=[source, compact], outputs=status)
            inspect_button.click(inspect, inputs=[source, compact], outputs=status)
            convert_button.click(convert, inputs=[source, compact], outputs=status)
        return [(block, "Fizgig INT4", "fizgig_int4")]

    script_callbacks.on_ui_tabs(tab)


def self_test():
    # Synthetic nibble codes including both asymmetric endpoints (-7 and +8).
    codes = (torch.arange(128) % 16).to(torch.uint8).reshape(2, 64)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).flatten()
    scales = torch.tensor([0.25, 0.5], dtype=torch.bfloat16)
    payload = torch.cat((packed, scales.view(torch.uint8)))
    expected = (codes.float() - 7) * scales.float()[:, None]
    assert torch.equal(decode(payload, (2, 64)).float(), expected)
    h = hadamard(torch.device("cpu")).float()
    assert torch.equal(h @ h.T, torch.eye(64))
    x = torch.eye(64, dtype=torch.bfloat16)
    out = packed_linear(x, payload, (2, 64))
    assert torch.equal(out.float(), h @ expected.T)
    original = torch.nn.Linear(64, 2, bias=False)
    module = PackedLinear(original, payload, (2, 64))
    assert torch.equal(module(x), out)
    assert module.weight.numel() == 68
    for bad in (payload.float(), payload[:-1]):
        try:
            parts(bad, (2, 64))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid payload accepted")
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(42)
        w = torch.randn(5, 128).to(dtype)
        a = quantize_projection(w, rows=2)
        b = quantize_projection(w, rows=5)
        assert torch.equal(a, b)
        recovered = decode(a, (5, 128)).float().reshape(-1, 64) @ h
        rel = (recovered.reshape(w.shape)-w.float()).norm()/w.float().norm()
        assert rel < 0.2, rel
        z = quantize_projection(torch.zeros(2, 64, dtype=dtype))
        assert torch.count_nonzero(decode(z, (2, 64))) == 0
    assert len(infer_projection_keys(projection_keys(12))) == 96
    # A real safetensors round trip, independent of the full-size source model.
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    import sys
    with tempfile.TemporaryDirectory() as tmp:
        source_path = Path(tmp)/"source.safetensors"
        output_path = Path(tmp)/"output.safetensors"
        torch.manual_seed(19)
        src = {k: torch.randn(64, 64).bfloat16() for k in projection_keys(1)}
        src.update({"first.weight": torch.randn(64, 64).half(),
                    "last.linear.weight": torch.randn(64, 64).half(),
                    "txtfusion.projector.weight": torch.randn(1, 12).half(),
                    "txtfusion.layerwise_blocks.0.prenorm.scale": torch.ones(64).bfloat16(),
                    "tproj.1.weight": torch.randn(64, 64).bfloat16()})
        fp8key = "blocks.0.attn.wq.weight"
        int8key = "blocks.0.attn.wk.weight"
        if FP8_DTYPES:
            src[fp8key] = src[fp8key].to(FP8_DTYPES[0])
            src["blocks.0.attn.wq.weight_scale"] = torch.tensor(.5)
        src[int8key] = torch.round(src[int8key].float()*16).to(torch.int8)
        src["blocks.0.attn.wk.weight_scale"] = torch.full((64,), 1/16)
        save_file(src, str(source_path))
        expected_bytes, _ = inspect_source(source_path, True)
        with safe_open(str(source_path), framework="pt", device="cpu") as f:
            mapping, specs, configs, _, _ = plan_source(f, True)
            if FP8_DTYPES:
                assert torch.equal(read_source_tensor(f, mapping, configs, fp8key), src[fp8key].float()*.5)
            assert torch.equal(read_source_tensor(f, mapping, configs, int8key), src[int8key].float()/16)
        original_hash = sha256(source_path)
        # Simulate a detached/broken Gradio tracker after the first projection.
        progress_calls = []
        def broken_progress(*args, **kwargs):
            progress_calls.append(args)
            raise IndexError("list index out of range")
        convert_finetune(source_path, output_path, rows=16, device="cpu", compact=True,
                         progress=broken_progress)
        assert len(progress_calls) == 1, "Broken progress should be disabled after the first failure"
        assert sha256(source_path) == original_hash
        with safe_open(str(output_path), framework="pt", device="cpu") as f:
            assert f.metadata()["conversion_method"] == COMPACT_METHOD
            assert sum(f.get_tensor(k).numel()*f.get_tensor(k).element_size() for k in f.keys()) == expected_bytes
            assert not any(k.endswith(SCALE_SUFFIXES) for k in f.keys())
            assert torch.equal(f.get_tensor("txtfusion.projector.weight"), src["txtfusion.projector.weight"])
            assert set(json.loads(f.metadata()[FORMAT])) == set(specs)
        fake_guess = SimpleNamespace(guess=lambda sd: SimpleNamespace(huggingface_repo="krea/Krea-2-Raw"))
        fake_loader = SimpleNamespace(preprocess_state_dict=lambda sd: sd)
        with patch.dict(sys.modules, {"huggingface_guess": fake_guess}):
            sd, _, _ = load_standalone(output_path, fake_loader)
        assert fp8key+SHAPE_SUFFIX in sd and sd[fp8key].dtype == torch.uint8
        try:
            convert_finetune(source_path, output_path)
        except ValueError:
            pass
        else:
            raise AssertionError("Existing output overwritten")
    # Regular ConvRot is not Fizgig Sylvester H64. Verify inversion for all
    # common input group widths and that chunked conversion is equivalent.
    for group in (16,64,256):
        hreg = convrot_hadamard(group, torch.device("cpu"))
        assert torch.equal(hreg @ hreg.T, torch.eye(group))
        torch.manual_seed(31)
        w = torch.randn(7,256)
        rotated = (w.reshape(-1,group) @ hreg.T).reshape(w.shape)
        q = torch.round(rotated*16).clamp(-127,127).to(torch.int8)
        scaled = q.float()/16
        restored = undo_convrot(scaled, group)
        assert torch.allclose(restored,w,atol=.15,rtol=0)
        assert torch.equal(quantize_projection(scaled, rows=3, source_group=group),
                           quantize_projection(restored, rows=3))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"convrot.safetensors"
        output = Path(tmp)/"convrot-int4.safetensors"
        src = {k: torch.randn(64,256).bfloat16() for k in projection_keys(1)}
        src.update({"first.weight": torch.randn(64,64).half(),
                    "last.linear.weight": torch.randn(64,64).half(),
                    "txtfusion.projector.weight": torch.randn(1,12).half(),
                    "txtfusion.layerwise_blocks.0.prenorm.scale": torch.ones(64).bfloat16()})
        name = "blocks.0.attn.wq"
        key = name+".weight"
        src[key] = torch.randint(-100,101,(64,256),dtype=torch.int8)
        src[name+".weight_scale"] = torch.full((64,1),.0625)
        config = {"format":"int8_tensorwise","convrot":True,"convrot_groupsize":256}
        save_file(src,str(path),metadata={"_quantization_metadata":json.dumps({"layers":{name:config}})})
        size,info = inspect_source(path)
        assert "INT8 ConvRot H256" in info
        convert_finetune(path,output,rows=16)
        expected = quantize_projection(src[key].float()/16,rows=16,source_group=256)
        with safe_open(str(output),framework="pt",device="cpu") as f:
            assert torch.equal(f.get_tensor(key),expected)
        # Inline metadata format, used by Forge after metadata preprocessing.
        src[name+".comfy_quant"] = torch.tensor(list(json.dumps(config).encode()),dtype=torch.uint8)
        save_file(src,str(path))
        assert inspect_source(path)[0] == size
        bad = dict(config,convrot_groupsize=128)
        src[name+".comfy_quant"] = torch.tensor(list(json.dumps(bad).encode()),dtype=torch.uint8)
        save_file(src,str(path))
        try:
            inspect_source(path)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid ConvRot group accepted")
    # Online patching uses original coordinates and does not mutate packed bytes.
    before = module.weight.clone()
    delta = torch.full((2, 64), .125)
    module.weight_function = [lambda dense: dense + delta]
    expected_dense = (decode(payload, (2, 64)).float() @ h) + delta
    assert torch.equal(module(x), F.linear(x, expected_dense.bfloat16()))
    assert torch.equal(module.weight, before)
    module.weight_function = []
    assert torch.equal(module(x), out)
    adapter_class = type("LoRAAdapter", (), {"__module__": "comfy.weight_adapter.lora"})
    adapter = adapter_class()
    up = torch.tensor([[.25, .5], [-.5, .125]], dtype=torch.bfloat16)
    down = torch.arange(128).reshape(2, 64).remainder(5).bfloat16()/8
    adapter.weights = (up, down, 2., None, None, None)
    fn = SimpleNamespace(patch=[(.5, adapter, 1., None, None)])
    module.weight_function = [fn]
    expected_lora = out + .5*F.linear(F.linear(x, down), up)
    assert torch.equal(module(x), expected_lora)
    assert torch.equal(module.weight, before)
    module.weight_function = []
    assert torch.equal(module(x), out)
    print("Synthetic codec, converter, file round trip and online patch tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw")
    parser.add_argument("--archive")
    parser.add_argument("--output")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--inspect", metavar="CHECKPOINT")
    parser.add_argument("--convert", metavar="CHECKPOINT")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--projections-only", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.inspect:
        inspect_source(args.inspect, not args.projections_only)
    elif args.convert and args.output:
        convert_finetune(args.convert, args.output, args.rows, args.device, not args.projections_only)
    elif all((args.raw, args.archive, args.output)):
        export_standalone(args.raw, args.archive, args.output)
    else:
        parser.error("Use --inspect CHECKPOINT, --convert CHECKPOINT --output FILE, --raw RAW --archive ARCHIVE --output FILE, or --self-test")
elif not __import__("os").environ.get("FIZGIG_INT4_TEST_IMPORT"):
    install()
    register_ui()
