"""Experimental Forge Neo loader and standalone exporter for Fizgig Refined INT4.

No Forge source edits; ordinary checkpoints use the original loader.
Phase 1: base inference only. Do not use LoRAs with this prototype.
"""
import argparse
import hashlib
import json
import os
import re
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


def packed_linear(x, payload, shape, bias=None):
    # A single projection is decoded at a time. No persistent dense weight cache.
    # BF16 arithmetic matches the selected Fizgig base projection path.
    dtype = x.dtype
    with torch.autocast(x.device.type, enabled=False):
        y = F.linear(rotate(x.bfloat16()), decode(payload, shape))
        if bias is not None:
            y = y + bias.bfloat16()
    return y.to(dtype)


def export_standalone(raw_path, archive_path, output):
    raw_path, archive_path, output = map(Path, (raw_path, archive_path, output))
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Output must be a new .safetensors file")
    if sha256(raw_path) != RAW_SHA or sha256(archive_path) != ARCHIVE_SHA:
        raise ValueError("Expected locked Krea 2 RAW and Refined INT4 source files")
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        raise ValueError("Partial output already exists")
    created = False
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
                    parts(tensor, shape)
                else:
                    tensor = raw.get_tensor(key)
                tensors[key] = tensor
            created = True
            save_file(tensors, str(temporary), metadata={
                "fizgig_format": STANDALONE, "protocol": PROTOCOL,
                "raw_sha256": RAW_SHA, "archive_sha256": ARCHIVE_SHA,
                FORMAT: json.dumps(specs, separators=(",", ":")),
            })
        # Refuse a concurrent destination rather than overwrite an existing model.
        os.link(temporary, output)
        temporary.unlink()
        created = False
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    print(f"Standalone DiT: {output} ({output.stat().st_size:,} bytes)")


def quantize_projection(weight, rows=128, device="cpu"):
    """H64 groupwise INT4 with deterministic, local weight-MSE refinement.

    This is format-compatible with the locked archive, NOT its calibrated
    activation-aware refinement algorithm. Only one chunk is on the compute device.
    """
    if weight.ndim != 2 or weight.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Converter requires FP16/BF16 projection weights")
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


def source_inventory(source):
    names = list(source.keys())
    prefix = "model.diffusion_model."
    if any(k.startswith(prefix) for k in names):
        # Do not silently drop a bundled text encoder or VAE.
        if not all(k.startswith(prefix) for k in names):
            raise ValueError("Use a DiT-only checkpoint, not a bundled pipeline")
        mapping = {k[len(prefix):]: k for k in names}
    else:
        mapping = {k: k for k in names}
    for required in ("first.weight", "txtfusion.projector.weight",
                     "txtfusion.layerwise_blocks.0.prenorm.scale", "last.linear.weight"):
        if required not in mapping:
            raise ValueError(f"Not a supported native Krea 2 DiT: missing {required}")
    if any(k.endswith(SHAPE_SUFFIX) or k.endswith(".comfy_quant") for k in mapping):
        raise ValueError("Already packed or mixed quantized source not supported")
    expected = infer_projection_keys(mapping)
    for key in expected:
        sl = source.get_slice(mapping[key])
        if sl.get_dtype() not in ("F16", "BF16"):
            raise ValueError(f"{key}: expected FP16/BF16, got {sl.get_dtype()}")
        shape = sl.get_shape()
        if len(shape) != 2 or min(shape) <= 0 or shape[1] % 64:
            raise ValueError(f"Unsupported projection shape: {key}: {shape}")
    return mapping, expected


def inspect_source(path):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        mapping, expected = source_inventory(source)
        projected = sum((m*n//2 + 2*m*(n//64))
                        for m, n in (source.get_slice(mapping[k]).get_shape() for k in expected))
        remaining = 0
        for key, original in mapping.items():
            if key in expected:
                continue
            t = source.get_tensor(original)
            if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"Unsupported remaining tensor dtype: {key}: {t.dtype}")
            remaining += t.numel()*t.element_size()
    print(f"Compatible tensor inventory: {len(expected)//len(MODULES)} blocks, {len(expected)} projections")
    print(f"Estimated standalone tensor payload: {(projected+remaining)/1e9:.3f} GB")
    print("Full Forge architecture compatibility still requires strict model loading.")
    return projected+remaining


def convert_finetune(path, output, rows=128, device="cpu"):
    path, output = Path(path), Path(output)
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Output must be a new .safetensors file")
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        raise ValueError("Partial output already exists")
    inspect_source(path)
    identity = sha256(path)
    created = False
    try:
        with safe_open(str(path), framework="pt", device="cpu") as source:
            mapping, expected = source_inventory(source)
            specs, tensors = {}, {}
            done = 0
            for key, original in mapping.items():
                t = source.get_tensor(original)
                if key in expected:
                    specs[key] = {"shape": list(t.shape), "codec": PROTOCOL, "group": 64}
                    tensors[key] = quantize_projection(t, rows, device)
                    done += 1
                    print(f"INT4 {done}/{len(expected)} {key}", flush=True)
                else:
                    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise ValueError(f"Unsupported remaining tensor dtype: {key}")
                    tensors[key] = t
            check_specs(specs, expected, locked=False)
            created = True
            save_file(tensors, str(temporary), metadata={
                "fizgig_format": CONVERTED, "protocol": PROTOCOL,
                "source_sha256": identity, "conversion_method": CONVERSION_METHOD,
                FORMAT: json.dumps(specs, separators=(",", ":")),
            })
        if sha256(path) != identity:
            raise ValueError("Source changed during conversion")
        os.link(temporary, output)
        temporary.unlink()
        created = False
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    print(f"Converted DiT: {output} ({output.stat().st_size:,} bytes)")


def load_standalone(path, loader):
    """Return None for every checkpoint that does not opt into our format."""
    if not str(path).lower().endswith((".safetensors", ".sft")):
        return None
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        fmt = metadata.get("fizgig_format")
        if fmt not in (STANDALONE, CONVERTED):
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
            if (metadata.get("conversion_method") != CONVERSION_METHOD
                    or not re.fullmatch(r"[0-9a-f]{64}", metadata.get("source_sha256", ""))):
                raise ValueError("Invalid converted checkpoint provenance")
            expected = infer_projection_keys(source.keys())
        specs = json.loads(metadata[FORMAT])
        check_specs(specs, expected, locked=fmt == STANDALONE)
        if not expected <= set(source.keys()):
            raise ValueError("Incomplete standalone checkpoint")
        sd = {key: source.get_tensor(key) for key in source.keys()}
    if any(key.endswith(SHAPE_SUFFIX) for key in sd):
        raise ValueError("Unexpected reserved tensor key")
    logical = dict(sd)
    for key, spec in specs.items():
        shape = spec["shape"]
        parts(sd[key], shape)
        # Forge's model detection only needs logical shapes, not decoded matrices.
        logical[key] = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        sd[key + SHAPE_SUFFIX] = torch.tensor(shape, dtype=torch.int64)
    import huggingface_guess
    guess = huggingface_guess.guess(loader.preprocess_state_dict(logical))
    if "Krea-2" not in guess.huggingface_repo:
        raise ValueError("Refined INT4 checkpoint must identify as Krea 2")
    return loader.preprocess_state_dict(sd), metadata, guess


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
        if self.weight_function or self.bias_function:
            raise RuntimeError("Refined INT4 prototype does not support weight patches or LoRAs")
        # Device transfer preserves uint8. Never cast packed bytes to float.
        weight = self.weight.to(device=x.device)
        bias = None if self.bias is None else self.bias.to(device=x.device)
        return packed_linear(x, weight, self.logical_shape, bias)


def build_transformer(guess, state_dict):
    from backend import memory_management
    from backend.operations import using_forge_operations
    from backend.nn.krea import SingleStreamDiT

    config = guess.unet_config.copy()
    load_device = memory_management.get_torch_device()
    if load_device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Experimental Refined INT4 loader requires NVIDIA CUDA BF16")
    sd = dict(state_dict)
    markers = {k[:-len(SHAPE_SUFFIX)] for k in sd if k.endswith(SHAPE_SUFFIX)}
    if markers != projection_keys(config.get("layers", 28)):
        raise ValueError("Refined INT4 transformer projection inventory mismatch")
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
    # Fail early on unsupported Forge versions, before installing any hook.
    for fn in (original_load, original_component, original_add, original_patch):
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

    def add_patches(self, patches, *args, **kwargs):
        if patches and any(isinstance(m, PackedLinear) or hasattr(m, "logical_shape") and
                           isinstance(getattr(m, "weight", None), torch.Tensor) and
                           m.weight.dtype == torch.uint8 for m in self.model.modules()):
            raise RuntimeError("Refined INT4 prototype: LoRAs and model patches are not supported yet")
        return original_add(self, patches, *args, **kwargs)

    def patch_weight(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        if not re.search(r"(?:^|\.)blocks\.\d+\.(?:attn\.(?:wq|wk|wv|gate|wo)|mlp\.(?:up|gate|down))\.weight$", key):
            return original_patch(self, key, device_to, inplace_update, return_weight, force_cast)
        module_name, _, attr = key.rpartition(".")
        module = self.model.get_submodule(module_name) if module_name else self.model
        if attr == "weight" and hasattr(module, "logical_shape") and module.weight.dtype == torch.uint8:
            if key in self.patches:
                raise RuntimeError("Cannot merge a patch into packed Refined INT4 weights")
            return module.weight
        return original_patch(self, key, device_to, inplace_update, return_weight, force_cast)

    loader._load_unet = load
    loader.load_huggingface_component = component
    ModelPatcher.add_patches = add_patches
    ModelPatcher.patch_weight_to_device = patch_weight
    loader._fizgig_refined_int4_v1 = True
    print("[Fizgig Refined INT4] Experimental Forge Neo loader installed (base only)")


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
    print("Synthetic codec, converter and packed linear tests passed")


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
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.inspect:
        inspect_source(args.inspect)
    elif args.convert and args.output:
        convert_finetune(args.convert, args.output, args.rows, args.device)
    elif all((args.raw, args.archive, args.output)):
        export_standalone(args.raw, args.archive, args.output)
    else:
        parser.error("Use --inspect CHECKPOINT, --convert CHECKPOINT --output FILE, --raw RAW --archive ARCHIVE --output FILE, or --self-test")
else:
    install()
