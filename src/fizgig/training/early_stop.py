"""Early stopping on the fixed validation loss (training/val_loss.py): the run finishes once the validation loss has
not improved for `patience` checks in a row, and its best check's LoRA becomes the final one.

"Improved" means lower than the best so far by more than a small tolerance - `min_delta`, a fraction of the best
(0.001 = 0.1%) - so noise in the last digits doesn't count as progress. A resume carries the count on (its state is
saved with the run's resume state); a run continued after it stopped early starts counting afresh, and a resume that
changed what validation checks (a new section of the validation line) starts a new best.
"""

import os
import shutil
import uuid
import logging

logger = logging.getLogger(__name__)
EMBEDDED_BEST = "early-best.safetensors"

from fizgig.training.best_checkpoint import run_metadata_path, install_checkpoint


def owned_best_path(folder, name, run_id, token):
    """Resolve only a version explicitly referenced by this run's continuation."""
    if not run_id or not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        return None
    return run_metadata_path(os.path.join(folder, f"{name}-best-early-{token}.safetensors"), run_id)


def keep_best(folder, name, run_id, write):
    token = uuid.uuid4().hex
    path = owned_best_path(folder, name, run_id, token)
    install_checkpoint(path, write)
    return token, path


class BestRetention:
    """Delete only superseded versions created by this invocation.

    New sealed states embed independent best weights. Older externally referenced
    files are deliberately never adopted into the deletion set.
    """
    def __init__(self, folder, name, run_id):
        self.folder, self.name, self.run_id = folder, name, run_id
        self.created = {}

    def keep(self, write):
        token, path = keep_best(self.folder, self.name, self.run_id, write)
        self.created[token] = path
        return token, path

    def prune(self, active_token):
        for token, path in list(self.created.items()):
            if token == active_token:
                continue
            if path != owned_best_path(self.folder, self.name, self.run_id, token):
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("[early stop] could not prune superseded best: %s", exc)
                continue
            self.created.pop(token, None)

    def restore(self, state_dir, token, *, embedded=False):
        path = owned_best_path(self.folder, self.name, self.run_id, token)
        if embedded:
            # The sealed continuation owns an independent exact copy. Do not
            # trust a same-named external file in preference to that payload.
            from fizgig.training.state_safety import verified_state
            import filecmp
            source = os.path.join(state_dir, EMBEDDED_BEST)
            if not verified_state(state_dir, fresh=True) or not os.path.isfile(source):
                return None, None
            if path and os.path.isfile(path) and filecmp.cmp(source, path, shallow=False):
                return token, path
            return self.keep(lambda tmp: shutil.copyfile(source, tmp))
        return (token, path) if path and os.path.isfile(path) else (None, None)


def stop_at_boundary(*, epoch_only, epoch_finished):
    """Vesper seals full epochs; ordinary training can stop at any settled update."""
    return not epoch_only or epoch_finished


PATIENCE = 3              # checks without a better validation loss before the run stops
MIN_DELTA = 0.001         # what counts as better: below the best by more than 0.1% of it


class EarlyStop:
    def __init__(self, patience=PATIENCE, min_delta=MIN_DELTA):
        self.patience = max(1, int(patience))
        self.min_delta = max(0.0, float(min_delta))
        self.best = None          # the best validation loss so far
        self.best_step = None     # its step and epoch
        self.best_epoch = None
        self.bad = 0              # checks in a row since then without a better one
        self.seg = 0              # the validation line's section the best belongs to
        self.stopped = False
        self.best_saved = False   # the best check's LoRA is on disk
        self.best_token = None

    def observe(self, v, step, epoch, seg=0):
        """One check's loss -> "best" (a new best: keep its LoRA), "wait" (not better yet) or "stop"."""
        v = float(v)
        if seg != self.seg:                    # other images / noise now: the old best isn't comparable
            self.best, self.bad, self.seg, self.best_saved = None, 0, seg, False
        if self.best is None or v < self.best - self.min_delta * abs(self.best):
            self.best, self.best_step, self.best_epoch, self.bad = v, int(step), int(epoch), 0
            self.best_saved = False
            self.best_token = None
            return "best"
        self.bad += 1
        if self.bad >= self.patience:
            self.stopped = True
            return "stop"
        return "wait"

    def state_dict(self):
        return {k: getattr(self, k) for k in ("best", "best_step", "best_epoch", "bad", "seg", "stopped",
                                              "best_saved", "best_token")}

    def load_state_dict(self, d):
        """A resume's count back. One that had stopped early (a Continue for more epochs) counts afresh from its
        best; False then, else True."""
        if not isinstance(d, dict):
            return True
        for k in ("best", "best_step", "best_epoch", "bad", "seg", "best_saved", "best_token"):
            if k in d:
                setattr(self, k, d[k])
        if d.get("stopped"):
            self.bad, self.stopped = 0, False
            return False
        return True
