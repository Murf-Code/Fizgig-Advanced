"""Restore-point publication and identity checks for family training."""
import os
import json
import math
import shutil
import tempfile
import logging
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
            return isinstance(meta, dict) and isinstance(meta.get("epoch"), int)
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
