"""Restore-point publication and identity checks for family training."""
import os
import json
import math
import shutil
import tempfile
import logging
import hashlib
import uuid
from contextlib import contextmanager

log = logging.getLogger(__name__)

def parameter_identity(net, optimizer):
    """Names and shapes in the actual optimizer order, not just group counts."""
    named = dict(net.named_parameters()) if hasattr(net, "named_parameters") else {}
    if not named:
        return None
    by_id = {id(p): n for n, p in named.items()}
    return {"adapter": [[n, list(p.shape)] for n, p in named.items()],
            "groups": [[[by_id[id(p)], list(p.shape)] for p in g["params"]]
                       for g in optimizer.param_groups]}

def _structural_state(path, *, own_only=False):
    """Structural admission, not a numerical or power-loss durability guarantee."""
    def present(name):
        return os.path.isfile(os.path.join(path, name)) and os.path.getsize(os.path.join(path, name)) > 0
    try:
        if os.path.exists(os.path.join(path, "training_state.json")):
            if not all(present(n) for n in ("training_state.json", "lora.safetensors", "optimizer.pt")):
                return False
            with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
                meta = json.load(f)
            return isinstance(meta, dict) and isinstance(meta.get("epoch"), int)
        return not own_only and present("model.safetensors") and present("random_states_0.pkl")
    except (OSError, ValueError, TypeError):
        return False


_MANIFEST = "state_integrity.json"
_REQUIRED = {"training_state.json", "lora.safetensors", "optimizer.pt", "rng.pt"}
_OPTIONAL = {"ema.pt", "calibration.safetensors", "vesper-wip.pt", "early-best.safetensors"}
_hash_cache = {}


def _fingerprint(path, *, fresh=False):
    st = os.stat(path)
    ident = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    key = os.fspath(path)
    cached = _hash_cache.get(key)
    if not fresh and cached is not None and cached[0] == ident:
        return cached[1]
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    after = os.stat(path)
    if ident != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise OSError("checkpoint changed during verification")
    result = {"size": st.st_size, "sha256": digest.hexdigest()}
    if len(_hash_cache) >= 512:
        _hash_cache.clear()
    _hash_cache[key] = (ident, result)
    return result


def _manifest_names(meta):
    names = set(_REQUIRED)
    if meta.get("ema_active"):
        names.add("ema.pt")
    if meta.get("calibration_active"):
        names.add("calibration.safetensors")
    if meta.get("vesper_wip") is True:
        names.add("vesper-wip.pt")
    if meta.get("early_stop_embedded") is True:
        names.add("early-best.safetensors")
    return names


def _read_meta(path):
    with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
        return json.load(f)


def _readable_payload(path, names):
    # Read actual serialization without executing arbitrary pickle code. mmap avoids
    # materializing a second full optimizer on modern torch ZIP checkpoints.
    import torch
    from safetensors import safe_open
    for name in names:
        full = os.path.join(path, name)
        if name.endswith(".safetensors"):
            with safe_open(full, framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError("empty adapter payload")
        elif name.endswith(".pt"):
            data = torch.load(full, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(data, dict):
                raise ValueError("invalid checkpoint payload")
            if name == "optimizer.pt" and not (isinstance(data.get("state"), dict)
                    and isinstance(data.get("param_groups"), list)):
                raise ValueError("invalid optimizer payload")
            if name == "rng.pt" and not torch.is_tensor(data.get("torch")):
                raise ValueError("invalid RNG payload")
            if name == "ema.pt" and not isinstance(data.get("shadow"), list):
                raise ValueError("invalid EMA payload")
            del data


def seal_state(path):
    meta = _read_meta(path)
    names = _manifest_names(meta) | {n for n in _OPTIONAL if os.path.isfile(os.path.join(path, n))}
    _readable_payload(path, names)
    files = {n: _fingerprint(os.path.join(path, n), fresh=True) for n in sorted(names)}
    with open(os.path.join(path, _MANIFEST), "w", encoding="utf-8") as f:
        json.dump({"version": 1, "files": files}, f)


def verified_state(path, *, fresh=False):
    """Verify a sealed generation before any destructive retention decision."""
    try:
        if not _structural_state(path, own_only=True):
            return False
        meta = _read_meta(path)
        with open(os.path.join(path, _MANIFEST), encoding="utf-8") as f:
            manifest = json.load(f)
        files = manifest["files"]
        if manifest["version"] != 1 or not _manifest_names(meta) <= set(files) <= _REQUIRED | _OPTIONAL:
            return False
        return all(_fingerprint(os.path.join(path, n), fresh=fresh) == v for n, v in files.items())
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def complete_state(path, *, own_only=False):
    """Sealed checkpoints must verify; legacy states remain selectable, never authorize deletion."""
    if os.path.lexists(os.path.join(path, _MANIFEST)):
        return verified_state(path)
    if not _structural_state(path, own_only=own_only):
        return False
    try:
        if os.path.isfile(os.path.join(path, "training_state.json")):
            meta = _read_meta(path)
            if meta.get("integrity_version") or meta.get("vesper_wip") or meta.get("vesper_checkpoint"):
                return False  # a sealed state with its manifest missing is damaged
            if meta.get("parameter_identity") is not None:
                names = {"lora.safetensors", "optimizer.pt"}
                names |= {n for n in ("rng.pt", *_OPTIONAL) if os.path.isfile(os.path.join(path, n))}
                if meta.get("calibration_active"):
                    names.add("calibration.safetensors")
                _readable_payload(path, names)
        return True
    except Exception:
        return False


def resolve_state(path):
    path = os.fspath(path)
    if path.endswith(".previous") and complete_state(path, own_only=True):
        return path
    return available_state(path.removesuffix(".previous"))


def available_state(destination):
    """Prefer a complete canonical state, otherwise its surviving backup."""
    backup = os.fspath(destination) + ".previous"
    if verified_state(destination):
        return destination
    if verified_state(backup):
        return backup
    if complete_state(destination):
        return destination
    return backup if complete_state(backup, own_only=True) else None


def validate_optimizer_scalars(value, name="optimizer"):
    from fizgig.training.numerical_safety import NumericalError
    if isinstance(value, float) and not math.isfinite(value):
        raise NumericalError(f"nonfinite loaded resume optimizer scalar {name}")
    if isinstance(value, dict):
        for k, v in value.items():
            validate_optimizer_scalars(v, f"{name}/{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            validate_optimizer_scalars(v, f"{name}/{i}")


@contextmanager
def staged_state(destination):
    """Publish a complete directory; recover the prior directory on rename failure."""
    destination = os.fspath(destination)
    parent = os.path.dirname(os.path.abspath(destination))
    os.makedirs(parent, exist_ok=True)
    backup = destination + ".previous"
    # Do not discard an unverified legacy generation to make room for a replacement.
    if os.path.exists(backup):
        if verified_state(destination, fresh=True):
            if verified_state(backup, fresh=True):
                shutil.rmtree(backup)
            else:
                os.replace(backup, destination + ".unverified-" + uuid.uuid4().hex)
        elif complete_state(backup, own_only=True):
            if os.path.exists(destination):
                os.replace(destination, destination + ".incomplete-" + uuid.uuid4().hex)
            os.replace(backup, destination)
        else:
            raise RuntimeError(f"Uncertain restore-point replacement; preserve {destination} and {backup}")
    stage = tempfile.mkdtemp(prefix=".fizgig-state-", dir=parent)
    try:
        yield stage
        seal_state(stage)
        if not verified_state(stage):
            raise RuntimeError("Incomplete staged restore point")
        if os.path.exists(destination):
            os.replace(destination, backup)
        try:
            os.replace(stage, destination)
        except BaseException:
            if os.path.exists(backup) and not os.path.exists(destination):
                os.replace(backup, destination)
            raise
        # Re-read after publication before discarding the prior generation.
        if not verified_state(destination, fresh=True):
            raise RuntimeError("Published restore point failed integrity verification; prior state retained")
        if os.path.exists(backup):
            try:
                if verified_state(backup, fresh=True):
                    shutil.rmtree(backup)
                else:
                    os.replace(backup, destination + ".unverified-" + uuid.uuid4().hex)
            except OSError:
                log.warning("Previous restore point retained at %s", backup, exc_info=True)
    finally:
        if os.path.exists(stage):
            shutil.rmtree(stage, ignore_errors=True)


def validate_optimizer_layout(optimizer, sd):
    """For identified own-state checkpoints, reject incompatible state ownership before load."""
    import torch
    current = optimizer.param_groups
    saved = sd.get("param_groups", [])
    if len(saved) != len(current):
        raise RuntimeError("[resume] optimizer group count mismatch")
    owners = {}
    for old, new in zip(saved, current):
        if len(old["params"]) != len(new["params"]):
            raise RuntimeError("[resume] optimizer group parameter count mismatch")
        for i, p in zip(old["params"], new["params"]):
            if i in owners:
                raise RuntimeError("[resume] duplicate optimizer state owner")
            owners[i] = p
    if set(sd.get("state", {})) - set(owners):
        raise RuntimeError("[resume] optimizer state has unknown parameter owners")
    # Only algorithms whose named moments have parameter shape. Factored/quantized optimizers have distinct layouts.
    name = optimizer.__class__.__name__
    _validate_semantics(name, saved, sd.get("state", {}))
    if name in ("Adam", "AdamW", "BF16AdamWME", "SGD", "MuonME", "BatchedMuon", "SOAP", "LoRATSD"):
        for i, entry in sd.get("state", {}).items():
            for k in ("momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if k in entry and (not torch.is_tensor(entry[k]) or entry[k].shape != owners[i].shape):
                    raise RuntimeError(f"[resume] optimizer momentum shape mismatch: {i}/{k}")
    if name == "Adafactor" and type(optimizer).__module__.startswith("transformers."):
        # Transformers 4.57.6: the last two axes are factored, including rank > 2.
        for group in saved:
            for i in group["params"]:
                entry = sd.get("state", {}).get(i, {})
                if not entry:
                    continue
                shape = tuple(owners[i].shape)
                expected = ({"exp_avg_sq_row": shape[:-1],
                             "exp_avg_sq_col": shape[:-2] + shape[-1:]}
                            if len(shape) >= 2 else {"exp_avg_sq": shape})
                if group.get("beta1") is not None:
                    expected["exp_avg"] = shape
                for key, dims in expected.items():
                    t = entry.get(key)
                    if not torch.is_tensor(t) or tuple(t.shape) != dims or not t.is_floating_point():
                        raise RuntimeError(f"[resume] Adafactor state shape/dtype mismatch: {i}/{key}")
                if set(entry) != set(expected) | {"step", "RMS"}:
                    raise RuntimeError(f"[resume] Adafactor state keys mismatch: {i}")
    if type(optimizer).__module__.startswith("bitsandbytes.") and name in (
            "AdamW8bit", "PagedAdamW8bit", "AdEMAMix8bit", "PagedAdEMAMix8bit", "Lion8bit"):
        from importlib.metadata import version, PackageNotFoundError
        try:
            block_size = 256 if version("bitsandbytes") == "0.50.2" else None
        except PackageNotFoundError:
            block_size = None
        _validate_bnb_layout(name, owners, sd.get("state", {}), block_size)
    if name == "Polora":
        actual = getattr(optimizer, "pair_state", {})
        pairs = (sd.get("polora") or {}).get("pairs", {})
        if set(pairs) != set(actual):
            raise RuntimeError("[resume] PoLoRA pair state coverage mismatch")
        for i, expected in actual.items():
            if set(pairs[i]) != set(expected):
                raise RuntimeError(f"[resume] PoLoRA pair {i} state keys mismatch")
            for k, t in expected.items():
                v = pairs[i][k]
                if not torch.is_tensor(v) or v.shape != t.shape or v.dtype != t.dtype:
                    raise RuntimeError(f"[resume] PoLoRA pair {i} state shape/dtype mismatch: {k}")


def _validate_bnb_layout(name, owners, states, block_size):
    """Pinned bnb 0.50.2 moment layout; unknown versions get conservative structural checks."""
    import torch
    double = name in ("AdEMAMix8bit", "PagedAdEMAMix8bit")
    count = 1 if name == "Lion8bit" else 2
    for i, entry in states.items():
        if not entry:
            continue
        entry = _bnb_view(entry)
        _counter(entry.get("step"), f"{i}/step")
        p = owners[i]
        first = entry.get("state1")
        if not torch.is_tensor(first) or first.dtype not in (torch.uint8, torch.float32):
            raise RuntimeError(f"[resume] bitsandbytes state dtype mismatch: {i}/state1")
        for j in range(1, count + 1):
            dims = (2, *p.shape) if double and j == 1 else tuple(p.shape)
            key = f"state{j}"
            t = entry.get(key)
            if not torch.is_tensor(t) or tuple(t.shape) != dims or t.dtype != first.dtype:
                raise RuntimeError(f"[resume] bitsandbytes state shape/dtype mismatch: {i}/{key}")
            if first.dtype != torch.uint8:
                if j == 2:
                    _nonnegative(t, f"{i}/{key}")
                continue  # small parameters legitimately use FP32 state
            qmap = entry.get(f"qmap{j}")
            if not torch.is_tensor(qmap) or qmap.shape != (256,) or qmap.dtype != torch.float32:
                raise RuntimeError(f"[resume] bitsandbytes quantization map mismatch: {i}/{key}")
            scales = entry.get(f"absmax{j}")
            prefix = (2,) if double and j == 1 else ()
            if (not torch.is_tensor(scales) or scales.dtype != torch.float32
                    or tuple(scales.shape[:-1]) != prefix or scales.ndim != len(prefix) + 1
                    or scales.shape[-1] < 1):
                raise RuntimeError(f"[resume] bitsandbytes block scales mismatch: {i}/{key}")
            _nonnegative(scales, f"{i}/absmax{j}")
            if j == 2:
                _nonnegative(qmap, f"{i}/qmap{j}")
            if block_size is not None and scales.shape[-1] != (p.numel() + block_size - 1) // block_size:
                raise RuntimeError(f"[resume] bitsandbytes block count mismatch: {i}/{key}")


def _capture_torch_rng():
    import torch
    rng = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    return rng


def torch_rng_restorers(label, rng=None):
    """Capture torch RNGs for restore_all, or use a checkpoint's available streams."""
    import torch
    if rng is None:
        rng = _capture_torch_rng()
    actions = [(f"{label} CPU RNG", lambda: torch.set_rng_state(rng["torch"]))]
    if "cuda" in rng and torch.cuda.is_available():
        actions.append((f"{label} CUDA RNG", lambda: torch.cuda.set_rng_state_all(rng["cuda"])))
    if "mps" in rng and torch.backends.mps.is_available():
        actions.append((f"{label} MPS RNG", lambda: torch.mps.set_rng_state(rng["mps"])))
    return actions


def capture_global_rng():
    """Checkpoint global RNGs using only primitives and tensors (weights_only safe)."""
    import random
    import numpy as np
    n = np.random.get_state()
    rng = _capture_torch_rng()
    rng.update(python=random.getstate(), numpy=(n[0], n[1].tolist(), n[2], n[3], n[4]))
    return rng


def restore_global_rng(rng):
    """Legacy torch-only checkpoints remain supported."""
    import random
    import numpy as np
    for _, restore in torch_rng_restorers("resume", rng):
        restore()
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        name, keys, pos, has_gauss, cached = rng["numpy"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))


def resume_scheduler_steps(meta, *, start_epoch, global_step, updates_per_epoch, accum, mid, same_batch):
    """Reconstruct LambdaLR position from acknowledged optimizer updates, not microbatch count."""
    old_accum = meta.get("gradient_accumulation_steps")
    if same_batch and (old_accum is None or old_accum == accum):
        count = meta.get("scheduler_steps")
        if count is None and mid:
            count = mid.get("scheduler_steps")
        if type(count) is int and count >= 0:
            return count
        if old_accum is None and accum == 1:
            return global_step
    # Changed batching/accumulation is an explicit new schedule, not exact continuation.
    done = int(mid.get("steps", 0)) if mid else 0
    return start_epoch * updates_per_epoch + math.ceil(done / accum)


def _bnb_view(entry):
    """bnb 0.50.2 wraps quantized and FP32 moment tensors alike. Never mutate serialization."""
    key = "__bnb_optimizer_quant_state__"
    if key not in entry:
        return entry
    wrapped = entry[key]
    flat = {k: v for k, v in entry.items() if k != key}
    if not isinstance(wrapped, dict) or set(flat) & set(wrapped):
        raise RuntimeError("[resume] conflicting bitsandbytes wrapped state")
    return {**flat, **wrapped}


def _number(value, label):
    import torch
    if torch.is_tensor(value):
        if value.ndim != 0 or value.dtype == torch.bool or value.is_complex():
            raise RuntimeError(f"[resume] invalid scalar {label}")
        value = value.item()
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"[resume] invalid scalar {label}")
    return value


def _counter(value, label):
    n = _number(value, label)
    if n < 0 or n != int(n):
        raise RuntimeError(f"[resume] invalid step counter {label}")


def _nonnegative(value, label):
    import torch
    if not torch.is_tensor(value) or not value.is_floating_point() or not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise RuntimeError(f"[resume] invalid nonnegative variance/scale {label}")


def _validate_semantics(name, groups, states):
    """Domain checks for known native optimizers. Empty entries are legitimate lazy state."""
    if name == "SOAP":
        for entry in states.values():
            if isinstance(entry, dict) and "exp_avg_sq" in entry:
                _nonnegative(entry["exp_avg_sq"], "SOAP exp_avg_sq")
    native = name in ("Adam", "AdamW", "BF16AdamWME", "Adafactor", "AdamW8bit", "PagedAdamW8bit",
                      "AdEMAMix8bit", "PagedAdEMAMix8bit", "Lion8bit")
    for group in groups:
        if not native:
            continue
        for k in ("lr", "weight_decay"):
            if k in group and _number(group[k], k) < 0:
                raise RuntimeError(f"[resume] negative optimizer setting {k}")
        if "betas" in group:
            betas = group["betas"]
            if not isinstance(betas, (tuple, list)) or len(betas) != (3 if "AdEMAMix" in name else 2):
                raise RuntimeError("[resume] invalid optimizer betas")
            if any(not 0 <= _number(b, "beta") < 1 for b in betas):
                raise RuntimeError("[resume] invalid optimizer beta range")
        if group.get("beta1") is not None and not 0 <= _number(group["beta1"], "beta1") < 1:
            raise RuntimeError("[resume] invalid optimizer beta1")
        if "eps" in group:
            eps = group["eps"]
            values = eps if isinstance(eps, (tuple, list)) else [eps]
            if any(_number(v, "eps") < 0 for v in values):
                raise RuntimeError("[resume] invalid optimizer epsilon")
        if name == "Adafactor":
            if group.get("relative_step"):
                raise RuntimeError("[resume] Adafactor relative_step is incompatible with fixed-rate training")
            if _number(group.get("clip_threshold"), "clip_threshold") <= 0:
                raise RuntimeError("[resume] invalid Adafactor clip threshold")
            if _number(group.get("decay_rate"), "decay_rate") > 0:
                raise RuntimeError("[resume] invalid Adafactor decay rate")
        for i in group["params"]:
            entry = states.get(i, {})
            if not entry:
                continue
            if name in ("Adam", "AdamW", "BF16AdamWME", "Adafactor"):
                _counter(entry.get("step"), f"{i}/step")
            if name in ("Adam", "AdamW", "BF16AdamWME"):
                keys = {"step", "exp_avg", "exp_avg_sq"}
                if group.get("amsgrad"):
                    keys.add("max_exp_avg_sq")
                if not keys <= set(entry):
                    raise RuntimeError(f"[resume] missing initialized Adam state keys: {i}")
                import torch
                if not torch.is_tensor(entry["exp_avg"]) or not entry["exp_avg"].is_floating_point():
                    raise RuntimeError(f"[resume] invalid first moment: {i}")
            if name == "Adafactor" and _number(entry.get("RMS"), "RMS") < 0:
                raise RuntimeError("[resume] invalid Adafactor RMS")
            for key in ("exp_avg_sq", "max_exp_avg_sq", "exp_avg_sq_row", "exp_avg_sq_col"):
                if key in entry:
                    _nonnegative(entry[key], f"{i}/{key}")
