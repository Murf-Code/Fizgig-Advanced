"""Isolated native-factor candidate selection and independent confirmation.

The controller never writes model weights or checkpoints. Model-specific
predictors must implement reversible evaluation themselves. A returned factor
is a research candidate, not permission to modify an active training run.
"""
from dataclasses import dataclass
import math
import torch

from fizgig.training.lora_edit import LossGate, paired_gate, check_disjoint_sources
from .solvers import directional_response, subspace_update, combine_directions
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
                gate=LossGate(), max_directions=8, max_response_elements=2_000_000):
    """One teacher-free analytical learning cycle in a fixed small subspace.

    predict(native_factor, challenge) returns its velocity prediction; it must
    be deterministic and free of persistent side effects. Each source has
    equal weight in the solve and selection (one challenge per source here).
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
    if sum(c.target.numel() for c in banks[0]) * len(ds) > max_response_elements:
        raise MemoryError("response matrix exceeds configured element budget")
    original = base.detach().cpu().clone()

    def vector(factor):
        # Normalize each source by its number of output components.
        parts = []
        for c in banks[0]:
            prediction = predict(factor.clone(), c)
            # Validate each case before flattening; total element count alone
            # can hide incorrect layouts or cross-case mismatches.
            residual(prediction, c.target)
            parts.append(prediction.detach().cpu().double().reshape(-1) * math.sqrt(weights[c.source_id] / c.target.numel()))
        return torch.cat(parts)

    target = torch.cat([c.target.detach().cpu().double().reshape(-1) * math.sqrt(weights[c.source_id] / c.target.numel()) for c in banks[0]])
    prediction, j = directional_response(vector, original, ds, step=step)
    coeff = subspace_update(j, residual(prediction, target), damping=damping, radius=radius)

    def losses(factor, bank):
        return [weights[c.source_id] * float(residual(predict(factor.clone(), c), c.target).square().mean()) for c in bank]

    before = losses(original, banks[1])
    attempts, winner = [], None
    for fraction in fractions:
        candidate = combine_directions(original, ds, coeff, fraction=fraction)
        if torch.equal(candidate, original):
            attempts.append({"fraction": fraction, "skipped": "native no-op"})
            continue
        report = paired_gate(before, losses(candidate, banks[1]), gate)
        attempts.append({"fraction": fraction, **report})
        if report["passed"] and (winner is None or report["relative_gain"] > winner[0]):
            winner = report["relative_gain"], candidate
    if winner is None:
        return CycleResult(False, original, tuple(attempts), None)
    candidate = winner[1]
    result = paired_gate(losses(original, banks[2]), losses(candidate, banks[2]), gate)
    return CycleResult(result["passed"], candidate if result["passed"] else original, tuple(attempts), result)
