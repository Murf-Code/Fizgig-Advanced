"""Forward-only Krea 2 LoRA editing experiment on an isolated loaded model.

Inputs are existing cached full-resolution latents, exact noise and conditioning.
Discovery uses matched good/bad activation summaries. Selection chooses one
candidate; confirmation is run once on that candidate, never used to rank edits.
All trial edits are reverted, including on exceptions. No live optimizer/EMA.
"""
from dataclasses import dataclass
from collections import defaultdict
import math
import time

import torch
from torch import nn

from fizgig.families.lora import LoRALinear
from fizgig.training.lora_edit import (
    LossGate, attenuate_output, check_disjoint_sources, contrast_direction, paired_gate,
)


@dataclass(frozen=True)
class EditCase:
    source_id: str
    latent: torch.Tensor
    noise: torch.Tensor
    sigma: float
    cond: dict


@dataclass(frozen=True)
class DiscoveryPair:
    good: EditCase
    bad: EditCase


def _validate_case(case, patch, device):
    if not isinstance(case.source_id, str) or not case.source_id:
        raise ValueError("source ID required")
    z, e = case.latent, case.noise
    if z.ndim != 4 or z.shape[0] != 1 or z.shape != e.shape:
        raise ValueError("case requires a single latent and matching noise")
    if min(z.shape[-2:]) < patch or any(v % patch for v in z.shape[-2:]):
        raise ValueError("unaligned latent grid")
    if not z.is_floating_point() or not e.is_floating_point():
        raise ValueError("latent and noise must be floating")
    if z.device.type != "cpu" or e.device.type != "cpu":
        raise ValueError("keep case latents and noise on CPU; stream one case at a time")
    if not math.isfinite(case.sigma) or not 0 <= case.sigma <= 1:
        raise ValueError("sigma must be actual flow noise in [0,1]")
    if not isinstance(case.cond, dict) or not {"hidden_states", "attention_mask"} <= case.cond.keys():
        raise ValueError("cached text conditioning required")
    if any(not isinstance(v, torch.Tensor) or v.device.type != "cpu" for v in case.cond.values()):
        raise ValueError("keep conditioning tensors on CPU")


def _adapter_up(model, block, suffix, adapter_name):
    name = f"blocks.{block}.{suffix}"
    module = model.get_submodule(name)
    if not isinstance(module, LoRALinear) or adapter_name not in module.adapters:
        raise ValueError(f"missing linear LoRA at {name}")
    adapter = module.adapters[adapter_name]
    if not isinstance(adapter, nn.Sequential) or len(adapter) != 2 or not all(isinstance(x, nn.Linear) for x in adapter):
        raise ValueError(f"ordinary two-factor LoRA required at {name}")
    scale = module.scales.get(adapter_name, 0)
    if not math.isfinite(scale) or scale == 0:
        raise ValueError(f"inactive or invalid adapter scale at {name}")
    if adapter[1].weight.grad is not None or adapter[0].weight.grad is not None:
        raise ValueError("use isolated model with no existing gradients")
    return name, adapter[1].weight


@torch.no_grad()
def search_lora_edits(driver, model, *, adapter_name, discovery, selection, confirmation,
                      blocks, strengths=(0.05, 0.10), gate=LossGate(), max_candidates=24,
                      max_cases=128):
    """Return a report and CPU native factors for at most one confirmed edit.

    The paper's block-output contrast is measured over image rows only.
    Each candidate attenuates both main block output projections (attention
    wo and MLP down), but only their LoRA contribution. Block gates and base
    weights are untouched. This is not an exact edit of the original paper's
    full weight matrices. Requires an isolated eval model; no swap/compile.
    The caller owns labeling, matched caption/content strata and data splits.
    """
    if model.training or any(m.training for m in model.modules()):
        raise ValueError("isolated eval model required")
    if driver.global_replay or getattr(model, "blocks_to_swap", 0):
        raise ValueError("initial edit probe requires Standard without block swap")
    if any(getattr(b, "_handles_checkpointing", False) or getattr(b, "_refined_compiled_math", None) is not None
           for b in model.blocks):
        raise ValueError("compiled blocks are not qualified")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("use an isolated model with no existing gradients")
    discovery, selection, confirmation = tuple(discovery), tuple(selection), tuple(confirmation)
    blocks, strengths = tuple(blocks), tuple(strengths)
    if not discovery or not selection or not confirmation or len(discovery) < 2:
        raise ValueError("need at least two discovery pairs and nonempty evaluation splits")
    if 2 * len(discovery) + len(selection) + len(confirmation) > max_cases:
        raise ValueError("case budget exceeded")
    if not blocks or len(set(blocks)) != len(blocks) or any(not isinstance(b, int) or not 0 <= b < len(model.blocks) for b in blocks):
        raise ValueError("invalid block selection")
    if not strengths or len(set(strengths)) != len(strengths) or any(not math.isfinite(a) or not 0 < a <= .25 for a in strengths):
        raise ValueError("invalid candidate strengths")
    if len(blocks) * len(strengths) > max_candidates:
        raise ValueError("candidate budget exceeded")
    cases = [c for pair in discovery for c in (pair.good, pair.bad)] + list(selection) + list(confirmation)
    check_disjoint_sources([c.source_id for p in discovery for c in (p.good, p.bad)],
                           [c.source_id for c in selection], [c.source_id for c in confirmation])
    # One discovery pair per source, avoiding repeated-source weighting.
    ids = [c.source_id for p in discovery for c in (p.good, p.bad)]
    if len(set(ids)) != len(ids):
        raise ValueError("discovery pairs need distinct source IDs")
    targets = {b: [_adapter_up(model, b, s, adapter_name) for s in ("attn.wo", "mlp.down")] for b in blocks}
    device = next(iter(targets.values()))[0][1].device
    if any(w.device != device for entries in targets.values() for _, w in entries):
        raise ValueError("all editable factors must be on one device")
    patch = model.config.patch
    for case in cases:
        _validate_case(case, patch, device)
    for pair in discovery:
        if pair.good.latent.shape != pair.bad.latent.shape or pair.good.sigma != pair.bad.sigma:
            raise ValueError("discovery pairs must match latent grid and sigma")
    started = time.perf_counter()

    def loss(case):
        t = torch.tensor([case.sigma], device=device, dtype=torch.float32)
        out = driver.loss_at(model, case.latent.to(device), case.noise.to(device), t, case.cond)
        if out.ndim or not torch.isfinite(out).item() or out.item() < 0:
            raise ValueError("invalid denoising loss")
        return float(out.item())

    # Capture only one pooled hidden vector per block per case, no activation bank.
    vectors = {}
    image_rows = 0

    def hook_for(block):
        def hook(_, __, output):
            if block in vectors or output.ndim != 3 or output.shape[0] != 1 or output.shape[1] < image_rows:
                raise ValueError("unexpected block activation layout or repeated block call")
            vectors[block] = output[:, :image_rows].float().mean(dim=(0, 1)).cpu()
        return hook

    def measure(case):
        nonlocal image_rows
        image_rows = (case.latent.shape[-2] // patch) * (case.latent.shape[-1] // patch)
        vectors.clear()
        value = loss(case)
        if set(vectors) != set(blocks):
            raise ValueError("missing block activations")
        return value, dict(vectors)

    handles = []
    good, bad = defaultdict(list), defaultdict(list)
    discovery_losses = []
    try:
        for b in blocks:
            handles.append(model.blocks[b].register_forward_hook(hook_for(b)))
        for pair in discovery:
            gl, gv = measure(pair.good)
            bl, bv = measure(pair.bad)
            discovery_losses.append({"good_source": pair.good.source_id, "bad_source": pair.bad.source_id,
                                     "good_loss": gl, "bad_loss": bl})
            for b in blocks:
                good[b].append(gv[b])
                bad[b].append(bv[b])
    finally:
        for h in handles:
            h.remove()

    def eval_sources(bank):
        per_source = defaultdict(list)
        for case in bank:
            per_source[case.source_id].append(loss(case))
        return [math.fsum(per_source[k]) / len(per_source[k]) for k in sorted(per_source)]

    def trial(block, strength, direction, bank):
        entries = targets[block]
        originals = [(n, w, w.detach().to("cpu", copy=True)) for n, w in entries]
        edited = {n: attenuate_output(old, direction, strength) for n, _, old in originals}
        if all(torch.equal(edited[n], old) for n, _, old in originals):
            return None, None, None
        try:
            for n, w, _ in originals:
                w.copy_(edited[n])
            scores = eval_sources(bank)
        finally:
            for _, w, old in originals:
                w.copy_(old)
        return scores, {n: old for n, _, old in originals}, edited

    baseline = eval_sources(selection)
    attempts = []
    winner = None
    for b in blocks:
        try:
            direction = contrast_direction(torch.stack(good[b]), torch.stack(bad[b]))
        except ValueError as exc:
            attempts.append({"block": b, "skipped": str(exc)})
            continue
        for strength in strengths:
            scores, _, _ = trial(b, strength, direction, selection)
            if scores is None:
                attempts.append({"block": b, "strength": strength, "skipped": "native-dtype no-op"})
                continue
            result = paired_gate(baseline, scores, gate)
            attempts.append({"block": b, "strength": strength, **result})
            if result["passed"] and (winner is None or result["relative_gain"] > winner[0]):
                winner = (result["relative_gain"], b, strength, direction)
    report = {"discovery": discovery_losses, "selection_attempts": attempts,
              "accepted": False, "confirmation": None, "block": None, "strength": None,
              "seconds": None}
    candidate = None
    if winner is not None:
        _, b, strength, direction = winner
        baseline_confirm = eval_sources(confirmation)
        scores, originals, edited = trial(b, strength, direction, confirmation)
        report["confirmation"] = paired_gate(baseline_confirm, scores, gate)
        report["block"], report["strength"] = b, strength
        report["accepted"] = report["confirmation"]["passed"]
        if report["accepted"]:
            candidate = {"adapter_name": adapter_name, "original": originals, "edited": edited}
    report["seconds"] = time.perf_counter() - started
    return report, candidate
