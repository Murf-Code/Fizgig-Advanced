"""Actual tiny Krea 2 flow-target learning and controlled repair, CPU only.

Randomly initialized miniature architecture, synthetic structured latents,
one output-head LoRA, fixed A. No full-sized model or image quality claims.
"""
import time
from types import SimpleNamespace

import pytest
import torch

from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.readout import fit_readout_cycle
from fizgig.training.lora_edit import LossGate
from test_krea2_global_replay import _tiny_dit


def _bank(backend, start, count):
    # Distinct latent sources drawn from one intentionally easy synthetic
    # concept distribution. Independent actual noise and timestep draws.
    g = torch.Generator().manual_seed(800 + start)
    cond = {"hidden_states": torch.randn(1, 3, 1, 16, generator=torch.Generator().manual_seed(13)),
            "attention_mask": torch.tensor([[True, True, False]])}
    template = torch.stack([torch.full((8, 8), 2.), torch.full((8, 8), -1.5)])[None]
    return [backend.make_case(template + .3 * torch.randn(template.shape, generator=g), cond,
                              source_id=f"synthetic-{start+i}", seed=9000+start+i,
                              min_t=.02, max_t=.12) for i in range(count)]


def _mean(backend, name, b, cases):
    return sum(float((backend.predict(c, target_name=name, candidate=b).float()
                      - c.target.float()).square().mean()) * c.loss_weight for c in cases) / len(cases)


def _fit(backend, name, b, start):
    bank = _bank(backend, start, 24)
    return fit_readout_cycle(backend, name, b, bank[:12], bank[12:18], bank[18:],
                             damping=.001, radius=16., gate=LossGate(.005, .05))


def test_tiny_krea2_latent_forge_learning_and_repair():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        dit = _tiny_dit(layers=2, patch=2).requires_grad_(False)
        layer = LoRALinear(dit.last.linear)
        layer.add("lora", 8, 8., True)
        dit.last.linear = layer
        dit.eval()
    name = "last.linear"
    network = SimpleNamespace(dit=dit, driver=get("krea2").load_driver(), wrapped={name: layer})
    backend = FamilyBackend(network, device="cpu")
    zero = backend.read_factor(name)
    assert torch.count_nonzero(zero) == 0
    initial = {n: p.clone() for n, p in dit.state_dict().items()}
    assert all(not p.requires_grad for n, p in dit.named_parameters() if ".adapters." not in n)
    # Do not evaluate the untouched final test bank until both learning
    # cycles and the independent damage-repair proposal have finished.
    started = time.perf_counter()
    first = _fit(backend, name, zero, 0)
    assert first.accepted, first.selection
    second = _fit(backend, name, first.factor, 100)
    learned = second.factor
    assert torch.count_nonzero(learned) > 0
    # Negative scaling of the learned adapter creates controlled damage.
    # Repair receives only the damaged factor and fresh known flow targets,
    # not the original learned factor or teacher predictions.
    damaged = -learned.clone()
    repaired = _fit(backend, name, damaged, 200)
    assert repaired.accepted, repaired.selection
    final = _bank(backend, 300, 12)
    before = _mean(backend, name, zero, final)
    after = _mean(backend, name, learned, final)
    corrupted = _mean(backend, name, damaged, final)
    recovered = _mean(backend, name, repaired.factor, final)
    print(f"LATENT_FORGE_TINY zero={before:.6f} learned={after:.6f} damaged={corrupted:.6f} "
          f"repaired={recovered:.6f} cycles={1+int(second.accepted)} seconds={time.perf_counter()-started:.3f}")
    assert after < .95 * before
    assert corrupted > after
    assert recovered < .95 * corrupted
    assert all(torch.equal(p, initial[n]) for n, p in dit.state_dict().items())
    assert all(p.grad is None for p in dit.parameters())
    assert not layer._forward_hooks


def test_readout_disallows_internal_projection_and_removes_hook():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        dit = _tiny_dit(layers=2, patch=2)
        layer = LoRALinear(dit.blocks[0].mlp.down)
        layer.add("lora", 2, 2., True)
        dit.blocks[0].mlp.down = layer
        dit.eval()
    name = "blocks.0.mlp.down"
    backend = FamilyBackend(SimpleNamespace(dit=dit, driver=get("krea2").load_driver(),
                                            wrapped={name: layer}), device="cpu")
    b = backend.read_factor(name)
    c = _bank(backend, 0, 1)[0]
    with pytest.raises(ValueError, match="requires last.linear"):
        backend.readout_sample(name, b, c)
    assert not layer._forward_hooks
    assert torch.equal(backend.read_factor(name), b)


def test_readout_rejects_stats_budget_and_source_overlap():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        dit = _tiny_dit(layers=2, patch=2)
        layer = LoRALinear(dit.last.linear)
        layer.add("lora", 2, 2., True)
        dit.last.linear = layer
        dit.eval()
    name = "last.linear"
    backend = FamilyBackend(SimpleNamespace(dit=dit, driver=get("krea2").load_driver(),
                                            wrapped={name: layer}), device="cpu")
    b = backend.read_factor(name)
    bank = _bank(backend, 0, 3)
    with pytest.raises(MemoryError, match="statistics"):
        fit_readout_cycle(backend, name, b, bank[:1], bank[1:2], bank[2:], max_stat_elements=1)
    with pytest.raises(ValueError, match="overlap"):
        fit_readout_cycle(backend, name, b, bank[:1], bank[1:2], bank[:1])
