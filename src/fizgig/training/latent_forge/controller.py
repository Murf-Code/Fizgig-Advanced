"""Isolated native-factor candidate selection and independent confirmation.

The controller never writes model weights or checkpoints. Model-specific
predictors must implement reversible evaluation themselves. A returned factor
is a research candidate, not permission to modify an active training run.
"""
from dataclasses import dataclass
import math
import torch

from fizgig.training.lora_edit import LossGate, paired_gate, check_disjoint_sources
from .solvers import streaming_subspace_update, combine_directions
from .challenges import residual


@dataclass(frozen=True)
class CycleResult:
    accepted: bool
    factor: torch.Tensor
    selection: tuple
    confirmation: dict | None


@torch.no_grad()
def solve_cycle(base, directions, discovery, selection, confirmation, predict, *,
                step=1e-3, damping=1e-4, radius=1.0, fractions=(1., .5, .25),
                gate=LossGate(), max_directions=8, max_response_elements=2_000_000,
                scheme="central"):
    """One teacher-free analytical learning cycle in a fixed small subspace.

    predict(native_factor, challenge) returns its family-native prediction; it must
    be deterministic and free of persistent side effects. Each source is normalized by its output size and weighted by the
    family's native loss weight (one challenge per source here).
    Only the winning selection candidate is tested on confirmation.
    """
    banks = tuple(tuple(x) for x in (discovery, selection, confirmation))
    check_disjoint_sources(*([c.source_id for c in bank] for bank in banks))
    if any(len({c.source_id for c in bank}) != len(bank) for bank in banks):
        raise ValueError("initial cycle requires one challenge per source in each split")
    weights = {}
    for bank in banks:
        for c in bank:
            w = float(getattr(c, "loss_weight", 1.0))
            if not math.isfinite(w) or w <= 0:
                raise ValueError("invalid challenge loss weight")
            weights[c.source_id] = w
    ds = tuple(directions)
    if not ds or len(ds) > max_directions:
        raise ValueError("direction budget exceeded")
    original = base.detach().cpu().clone()
    coeff = streaming_subspace_update(predict, original, ds, banks[0], step=step,
                                     damping=damping, radius=radius,
                                     max_response_elements=max_response_elements, scheme=scheme)

    return screen_candidates(original, ((f, combine_directions(original, ds, coeff, fraction=f)) for f in fractions),
                             banks[1], banks[2], predict, gate=gate)


@torch.no_grad()
def screen_candidates(original, candidates, selection, confirmation, predict, *, gate=LossGate()):
    """Shared native-forward acceptance policy; confirm only the winner.

    Discovery separation is checked by the calling solver. Never choose a
    runner-up using the confirmation scores.
    """
    selection, confirmation = tuple(selection), tuple(confirmation)
    if not selection or not confirmation:
        raise ValueError("nonempty evaluation splits required")
    if {c.source_id for c in selection} & {c.source_id for c in confirmation}:
        raise ValueError("evaluation source overlap")

    def losses(factor, bank):
        out = []
        for c in bank:
            weight = float(getattr(c, "loss_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("invalid challenge loss weight")
            out.append(weight * float(residual(predict(factor.clone(), c), c.target).square().mean()))
        return out

    before = losses(original, selection)
    attempts, winner = [], None
    for label, candidate in candidates:
        if candidate.shape != original.shape or candidate.dtype != original.dtype or not torch.isfinite(candidate).all():
            raise ValueError("candidate must preserve native shape and dtype")
        if torch.equal(candidate, original):
            attempts.append({"fraction": label, "skipped": "native no-op"})
            continue
        report = paired_gate(before, losses(candidate, selection), gate)
        attempts.append({"fraction": label, **report})
        if report["passed"] and (winner is None or report["relative_gain"] > winner[0]):
            winner = report["relative_gain"], candidate.clone()
    if winner is None:
        return CycleResult(False, original.clone(), tuple(attempts), None)
    candidate = winner[1]
    result = paired_gate(losses(original, confirmation), losses(candidate, confirmation), gate)
    return CycleResult(result["passed"], candidate if result["passed"] else original.clone(), tuple(attempts), result)
