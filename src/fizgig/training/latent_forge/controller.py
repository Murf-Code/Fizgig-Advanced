"""Isolated native-factor candidate selection and independent confirmation.

The controller never writes model weights or checkpoints. Model-specific
predictors must implement reversible evaluation themselves. A returned factor
is a research candidate, not permission to modify an active training run.
"""
from dataclasses import dataclass
from itertools import islice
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
def screen_candidates(original, candidates, selection, confirmation, predict, *, gate=LossGate(),
                      source_major=None, max_candidate_bytes=64*1024*1024):
    """Shared native-forward acceptance policy; confirm only the winner.

    Prefix predictors opt into source-major evaluation: baseline and all
    candidates for one challenge are adjacent, so a single prefix is enough.
    Keep original candidate and source ordering for paired_gate and ties.
    Candidate groups are bounded by native tensor payload and eight entries;
    the budget excludes original/winner, temporary clones and scalar scores.
    If even one candidate exceeds the budget, use the original serial path.
    Predict must be deterministic and free of persistent side effects.
    """
    selection, confirmation = tuple(selection), tuple(confirmation)
    if not selection or not confirmation:
        raise ValueError("nonempty evaluation splits required")
    if {c.source_id for c in selection} & {c.source_id for c in confirmation}:
        raise ValueError("evaluation source overlap")
    if not isinstance(max_candidate_bytes, int) or max_candidate_bytes < 0:
        raise ValueError("invalid candidate memory budget")
    if source_major is None:
        source_major = bool(getattr(predict, "validation_source_major", False))
    factor_bytes = original.numel() * original.element_size()
    if not factor_bytes:
        raise ValueError("empty original factor")
    batch_size = min(8, max_candidate_bytes // factor_bytes)
    source_major = source_major and batch_size > 0

    def loss(factor, c):
        weight = float(getattr(c, "loss_weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("invalid challenge loss weight")
        return weight * float(residual(predict(factor.clone(), c), c.target).square().mean())

    def losses(factor, bank):
        return [loss(factor, c) for c in bank]

    def validated():
        for label, candidate in candidates:
            if candidate.shape != original.shape or candidate.dtype != original.dtype or not torch.isfinite(candidate).all():
                raise ValueError("candidate must preserve native shape and dtype")
            if torch.equal(candidate, original):
                yield label, None
            else:
                # A lazy generator may reuse its own buffer; snapshot each
                # grouped candidate before advancing the generator.
                yield label, candidate.detach().clone() if source_major else candidate

    attempts, winner = [], None

    def record(label, candidate, before, after):
        nonlocal winner
        if candidate is None:
            attempts.append({"fraction": label, "skipped": "native no-op"})
            return
        report = paired_gate(before, after, gate)
        attempts.append({"fraction": label, **report})
        if report["passed"] and (winner is None or report["relative_gain"] > winner[0]):
            winner = report["relative_gain"], candidate.clone()

    if not source_major:
        before = losses(original, selection)
        for label, candidate in validated():
            record(label, candidate, before,
                   None if candidate is None else losses(candidate, selection))
    else:
        before = None
        stream = iter(validated())
        while True:
            group = list(islice(stream, batch_size))
            if not group:
                if before is None:
                    before = losses(original, selection)
                break
            first = before is None
            if first:
                before = []
            after = [[] for _ in group]
            for c in selection:
                if first:
                    before.append(loss(original, c))
                for i, (_, candidate) in enumerate(group):
                    if candidate is not None:
                        after[i].append(loss(candidate, c))
            for (label, candidate), scores in zip(group, after):
                record(label, candidate, before, scores)
            # Do not retain the preceding group while assembling the next.
            del group, after, candidate, scores
    if winner is None:
        return CycleResult(False, original.clone(), tuple(attempts), None)
    candidate = winner[1]
    if source_major:
        before, after = [], []
        for c in confirmation:
            before.append(loss(original, c))
            after.append(loss(candidate, c))
    else:
        before, after = losses(original, confirmation), losses(candidate, confirmation)
    result = paired_gate(before, after, gate)
    return CycleResult(result["passed"], candidate if result["passed"] else original.clone(), tuple(attempts), result)
