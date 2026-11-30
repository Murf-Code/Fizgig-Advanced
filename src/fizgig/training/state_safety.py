"""Restore-point publication and identity checks for family training."""
import os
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

@contextmanager
def staged_state(destination):
    """Publish a complete directory; recover the prior directory on rename failure."""
    parent = os.path.dirname(os.path.abspath(destination))
    os.makedirs(parent, exist_ok=True)
    backup = destination + ".previous"
    # Recover an interrupted publication before attempting another replacement.
    if os.path.exists(backup):
        if not os.path.exists(destination):
            os.replace(backup, destination)
        elif os.path.isfile(os.path.join(destination, "training_state.json")):
            shutil.rmtree(backup)
        else:
            raise RuntimeError(f"Uncertain restore-point replacement; preserve {destination} and {backup}")
    stage = tempfile.mkdtemp(prefix=".fizgig-state-", dir=parent)
    try:
        yield stage
        if not os.path.isfile(os.path.join(stage, "training_state.json")):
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
