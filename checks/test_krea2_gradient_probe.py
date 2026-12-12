import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.gradient_probe import ProbeInput, paired_standard_probe
from test_krea2_global_replay import _tiny_dit


@pytest.fixture
def setup_probe():
    m = _tiny_dit(patch=2).requires_grad_(False).train()
    d = Krea2Driver()
    d.description = SimpleNamespace(n_blocks=2)
    net = FamilyLoRA(m, d)
    net.add_trainable(2, 2, blocks={"block_0", "block_1"})
    c = {"hidden_states": torch.randn(1, 3, 1, 16),
         "attention_mask": torch.tensor([[True, True, False]])}
    x = torch.randn(1, 2, 8, 8)
    a = ProbeInput(x, torch.randn_like(x), .5, "source", "full", "noise")

    def run(b=a):
        return paired_standard_probe(d, m, c, a, b, adapter=net,
                                     conditioning_id="caption", noise_relation="aligned")
    return m, d, net, c, a, run


def test_real_lora_coordinates_and_cross_grid(setup_probe):
    m, _, net, _, a, run = setup_probe
    state = {n: p.detach().clone() for n, p in m.named_parameters()}
    rng = torch.get_rng_state()
    v = run()
    assert set(v["metrics"]["groups"]) == dict(net.named_parameters()).keys()
    assert len(v["metrics"]["groups"]) == 32
    assert v["metrics"]["global"]["cosine"] == pytest.approx(1)
    assert v["metrics"]["global"]["relative_l2"] == 0
    b = replace(a, latent=a.latent[..., :4, :4], noise=a.noise[..., :4, :4], view_id="crop")
    assert run(b)["candidate"]["image_token_grid"] == [2, 2]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None and torch.equal(p, state[n]) for n, p in m.named_parameters())


def test_reject_bad_pairs_and_dirty_state(setup_probe):
    m, _, net, c, a, run = setup_probe
    for b, msg in [(replace(a, source_id="other"), "same source"),
                   (replace(a, sigma=.7), "same actual sigma"),
                   (replace(a, latent=a.latent.clone().requires_grad_()), "detached"),
                   (replace(a, noise=a.noise.clone().requires_grad_()), "detached")]:
        with pytest.raises(ValueError, match=msg):
            run(b)
    c["hidden_states"].requires_grad_()
    with pytest.raises(ValueError, match="detached"):
        run()
    c["hidden_states"].requires_grad_(False)
    p = next(p for p in m.parameters() if not p.requires_grad)
    for q in (p, net.parameters()[0]):
        q.grad = torch.ones_like(q)
        with pytest.raises(ValueError, match="existing gradients"):
            run()
        assert q.grad.eq(1).all()
        q.grad = None
        q.requires_grad_(not q.requires_grad)
        with pytest.raises(ValueError, match="unique LoRA"):
            run()
        q.requires_grad_(not q.requires_grad)
    m.alias = net.parameters()[0]
    with pytest.raises(ValueError, match="unique LoRA"):
        run()


def test_failure_restores_state(setup_probe, monkeypatch):
    m, d, _, _, _, run = setup_probe
    m.register_buffer("counter", torch.zeros(1))
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()

    def fail(*args):
        m.eval()
        m.counter.add_(1)
        torch.rand(1)
        random.random()
        np.random.rand()
        raise RuntimeError("injected")

    monkeypatch.setattr(d, "loss_at", fail)
    with pytest.raises(RuntimeError, match="injected"):
        run()
    assert m.training and not m.counter.item()
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(torch.get_rng_state(), rng[0]) and random.getstate() == rng[1]
    assert np.array_equal(np.random.get_state()[1], rng[2][1])
    assert np.random.get_state()[2:] == rng[2][2:]


def test_probe_reports_candidate_route_only(setup_probe):
    from fizgig.krea2.tread import make_route
    _, d, _, c, a, _ = setup_probe
    m = _tiny_dit(layers=4, patch=2).requires_grad_(False).train()
    d.description = SimpleNamespace(n_blocks=4)
    d._block_index = None
    net = FamilyLoRA(m, d)
    net.add_trainable(2, 2, blocks={f"block_{i}" for i in range(4)})
    route = make_route(start=1, end=3, image_tokens=16, keep_count=8, seed=123)
    result = paired_standard_probe(d, m, c, a, a, adapter=net, conditioning_id="caption",
                                   noise_relation="identical", candidate_route=route)
    assert "route" not in result["reference"]
    assert result["candidate"]["route"]["keep"] == list(route.keep)
    assert result["metrics"]["global"]["difference_norm"] > 0
    assert all(p.grad is None for p in m.parameters())
