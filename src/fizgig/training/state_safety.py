"""Restore-point publication and identity checks for family training."""
import os
import json
import math
import shutil
import tempfile
import logging
from contextlib import contextmanager

log = logging.getLogger(__name__)

# Same-named LoRATSD classes must not share optimizer resume state.
R13_IMPLEMENTATIONS = {
    "compact": {"id": "fizgig.lora_tsd.round13.compact", "schema": 1},
    "reference": {"id": "fizgig.lora_tsd.round13.reference", "schema": 1},
    "legacy": {"id": "fizgig.lora_tsd.legacy", "schema": 1},
}
_R13_MODULES = {
    "fizgig.training.lora_tsd_r13_compact": "compact",
    "fizgig.training.lora_tsd_r13_reference": "reference",
    "fizgig.training.lora_tsd_legacy": "legacy",
}


def optimizer_implementation(optimizer):
    recipe = getattr(optimizer, "_adam_research_recipe", None)
    if recipe is not None:
        return dict(recipe)
    mode = _R13_MODULES.get(type(optimizer).__module__)
    return dict(R13_IMPLEMENTATIONS[mode]) if mode else None


def validate_resume_implementation(meta, optimizer, *, vesper_case=None):
    current = optimizer_implementation(optimizer)
    saved = meta.get("optimizer_implementation")
    marked = meta.get("vesper_checkpoint") is True
    if saved != current or marked != bool(vesper_case):
        raise RuntimeError("[resume] incompatible optimizer implementation or Vesper checkpoint; start a new weights-only run instead")
    if marked and (current != R13_IMPLEMENTATIONS["compact"] or meta.get("vesper_case") != vesper_case):
        raise RuntimeError("[resume] incompatible Vesper checkpoint arm; start a new weights-only run instead")


def parameter_identity(net, optimizer):
    """Names and shapes in the actual optimizer order, not just group counts."""
    named = dict(net.named_parameters()) if hasattr(net, "named_parameters") else {}
    if not named:
        return None
    by_id = {id(p): n for n, p in named.items()}
    return {"adapter": [[n, list(p.shape)] for n, p in named.items()],
            "groups": [[[by_id[id(p)], list(p.shape)] for p in g["params"]]
                       for g in optimizer.param_groups]}

def complete_state(path, *, own_only=False):
    """Structural admission, not a numerical or power-loss durability guarantee."""
    def present(name):
        return os.path.isfile(os.path.join(path, name)) and os.path.getsize(os.path.join(path, name)) > 0
    try:
        if os.path.exists(os.path.join(path, "training_state.json")):
            if not all(present(n) for n in ("training_state.json", "lora.safetensors", "optimizer.pt")):
                return False
            with open(os.path.join(path, "training_state.json"), encoding="utf-8") as f:
                meta = json.load(f)
            if not isinstance(meta,dict) or not isinstance(meta.get("epoch"),int):
                return False
            if meta.get("vesper_checkpoint") and not all(present(n) for n in ("vesper-resume.pt","ema.pt","rng.pt")):
                return False
            return True
        return not own_only and present("model.safetensors") and present("random_states_0.pkl")
    except (OSError, ValueError, TypeError):
        return False


def available_state(destination):
    """Prefer a complete canonical state, otherwise its surviving backup."""
    if complete_state(destination):
        return destination
    backup = os.fspath(destination) + ".previous"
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
    parent = os.path.dirname(os.path.abspath(destination))
    os.makedirs(parent, exist_ok=True)
    backup = destination + ".previous"
    # Recover an interrupted publication before attempting another replacement.
    if os.path.exists(backup):
        if complete_state(destination, own_only=True):
            shutil.rmtree(backup)
        elif complete_state(backup, own_only=True):
            # Never discard the only complete state. Preserve an incomplete canonical directory for diagnosis.
            if os.path.exists(destination):
                import uuid
                os.replace(destination, destination + ".incomplete-" + uuid.uuid4().hex)
            os.replace(backup, destination)
        else:
            raise RuntimeError(f"Uncertain restore-point replacement; preserve {destination} and {backup}")
    stage = tempfile.mkdtemp(prefix=".fizgig-state-", dir=parent)
    try:
        yield stage
        if not complete_state(stage, own_only=True):
            raise RuntimeError("Incomplete staged restore point")
        if os.path.exists(destination):
            os.replace(destination, backup)
        try:
            os.replace(stage, destination)
        except BaseException:
            if os.path.exists(backup) and not os.path.exists(destination):
                os.replace(backup, destination)
            raise
        if os.path.exists(backup):
            try:
                shutil.rmtree(backup)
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
    recipe = getattr(optimizer, "_adam_research_recipe", None)
    if recipe is not None:
        for i, entry in sd.get("state", {}).items():
            if not entry:
                continue
            # Native bnb 0.50.2 serializes moments under its FSDP wrapper.
            # Inspect without rewriting the checkpoint or changing native loading.
            wrapper=getattr(optimizer,"_FSDP_WRAPPED_QUANT_STATE_KEY",None)
            if wrapper is not None and wrapper in entry:
                nested=entry[wrapper]
                if not isinstance(nested,dict) or set(nested)&set(entry):
                    raise RuntimeError("[resume] ambiguous Adam research wrapped moments")
                entry={**entry,**nested}
            age=entry.get("step")
            if type(age) is not int or not 0<=age<2**31-1:
                raise RuntimeError("[resume] invalid Adam research moment age")
            family=recipe["id"]
            for k,dims in (("state1",(2,*owners[i].shape) if "ademamix" in family else tuple(owners[i].shape)),):
                t=entry.get(k)
                if not torch.is_tensor(t) or tuple(t.shape)!=dims or t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()):
                    raise RuntimeError("[resume] invalid Adam research first moment")
            if "ademamix" in family:
                t=entry.get("state2")
                if not torch.is_tensor(t) or t.shape!=owners[i].shape or t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()) or bool((t<0).any()):
                    raise RuntimeError("[resume] invalid Adam research second moment")
    # Only algorithms whose named moments have parameter shape. Factored/quantized optimizers have distinct layouts.
    name = optimizer.__class__.__name__
    if name in ("Adam", "AdamW", "SGD", "MuonME", "BatchedMuon", "SOAP", "LoRATSD"):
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
            if block_size is not None and scales.shape[-1] != (p.numel() + block_size - 1) // block_size:
                raise RuntimeError(f"[resume] bitsandbytes block count mismatch: {i}/{key}")


def capture_global_rng():
    """Checkpoint global RNGs using only primitives and tensors (weights_only safe)."""
    import random
    import numpy as np
    import torch
    n = np.random.get_state()
    rng = {"torch": torch.get_rng_state(), "python": random.getstate(),
           "numpy": (n[0], n[1].tolist(), n[2], n[3], n[4])}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def restore_global_rng(rng):
    """Legacy torch-only checkpoints remain supported."""
    import random
    import numpy as np
    import torch
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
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
