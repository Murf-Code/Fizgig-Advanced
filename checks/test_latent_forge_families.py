"""Latent Forge family extension contract: use native objectives, not generic flow assumptions."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families.driver import FamilyDriver
from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.krea2.driver import Krea2Driver
from fizgig.sdxl.driver import SDXLDriver
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.lora_edit import LossGate
from test_krea2_global_replay import _tiny_dit
from test_anima_background_thinning import tiny


def _network(model, driver, wrapped=None):
    return SimpleNamespace(dit=model, driver=driver, wrapped=wrapped or {})


def _generator(seed=42):
    return torch.Generator(device="cpu").manual_seed(seed)


def _assert_loss_parity(backend, latent, cond, *, objective, seed=42, min_t=.2, max_t=.8):
    with torch.no_grad():
        native, _ = backend.driver.training_loss(
            backend.model, latent, cond, _generator(seed), min_t=min_t, max_t=max_t)
        case = backend.make_case(latent, cond, source_id="held-out-1", seed=seed,
                                 min_t=min_t, max_t=max_t)
        prediction = backend.predict(case)
        proxy = (prediction.float() - case.target.float()).square().mean() * case.loss_weight
    assert case.objective == objective
    assert prediction.shape == case.target.shape
    torch.testing.assert_close(proxy, native.cpu(), rtol=2e-6, atol=2e-6)
    return case


def test_real_tiny_krea2_native_objective_and_reversible_factor(monkeypatch):
    dit = _tiny_dit(layers=2, patch=2)
    driver = get("krea2").load_driver()
    # Wrap an ordinary native projection using the shared LoRA representation.
    name = "last.linear"
    layer = LoRALinear(dit.last.linear)
    layer.add("lora", 2, 2., True)
    dit.last.linear = layer
    dit.eval()
    backend = FamilyBackend(_network(dit, driver, {name: layer}), device="cpu")
    x = torch.randn(1, 2, 8, 8, generator=_generator())
    cond = {"hidden_states": torch.randn(1, 3, 1, 16, generator=_generator(8)),
            "attention_mask": torch.tensor([[True, True, False]])}
    c = _assert_loss_parity(backend, x, cond, objective="flow_velocity")
    assert c.target.shape == (1, 16, 8)
    assert backend.targets()[0].name == name
    b = backend.read_factor(name)
    initial = {n: t.clone() for n, t in dit.state_dict().items()}
    p = backend.predict(c)
    changed = backend.predict(c, target_name=name, candidate=b + .5)
    assert not torch.equal(p, changed)
    assert torch.equal(backend.predict(c), p)
    assert all(torch.equal(t, initial[n]) for n, t in dit.state_dict().items())
    assert all(param.grad is None for param in dit.parameters())

    def fail(*args, **kwargs):
        raise RuntimeError("injected forward error")

    monkeypatch.setattr(driver, "predict", fail)
    with pytest.raises(RuntimeError, match="injected"):
        backend.predict(c, target_name=name, candidate=b + .5)
    assert all(torch.equal(t, initial[n]) for n, t in dit.state_dict().items())


@pytest.mark.parametrize("key", ["anima", "anima_29b"])
def test_real_tiny_anima_family_objective(tiny, key):
    dit, _ = tiny
    driver = get(key).load_driver()
    backend = FamilyBackend(_network(dit, driver), device="cpu")
    x = torch.randn(1, 16, 8, 8, generator=_generator())
    c = _assert_loss_parity(backend, x, {}, objective="flow_velocity")
    assert c.target.shape == (1, 16, 1, 8, 8)
    assert c.state["xt"].shape == c.target.shape


class TinyUNet(nn.Module):
    """SDXL driver contract fixture, not the full SDXL architecture."""
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(4, 4, bias=False))
        self.proj.base.weight.data.zero_()
        self.proj.base.requires_grad_(False)
        self.proj.add("lora", 2, 2., True)

    def forward(self, x, t, encoder_hidden_states, added_cond_kwargs, return_dict):
        assert not torch.is_grad_enabled()
        assert encoder_hidden_states.shape[-1] == 2048
        assert added_cond_kwargs["text_embeds"].shape[-1] == 1280
        assert added_cond_kwargs["time_ids"].shape == (1, 6)
        return (self.proj(x.movedim(1, -1)).movedim(-1, 1),)


@pytest.mark.parametrize("prediction", ["epsilon", "v"])
def test_sdxl_illustrious_contract_with_offset_and_min_snr(monkeypatch, prediction):
    import fizgig.sdxl.driver as D
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    model = TinyUNet().eval()
    driver = get("sdxl").load_driver()
    driver.set_options({"prediction": prediction, "noise_offset": .0357, "min_snr": 5.})
    backend = FamilyBackend(_network(model, driver, {"proj": model.proj}), device="cpu")
    x = torch.randn(1, 4, 8, 8, generator=_generator())
    cond = {"hidden_states": torch.zeros(1, 3, 2048), "pooled": torch.zeros(1, 1280)}
    c = _assert_loss_parity(backend, x, cond, objective="ddpm_" + prediction)
    a = c.state["a"]
    expected = c.state["noise"] if prediction == "epsilon" else a.sqrt()*c.state["noise"] - (1-a).sqrt()*x
    assert torch.equal(c.target, expected)
    assert c.loss_weight > 0
    assert c.target.shape == x.shape


class ExampleDriver(FamilyDriver):
    """Example extension with a deliberately different prediction layout/objective."""
    def block_of(self, name):
        return "example-block"

    def latent_forge_case(self, dit, latents, generator, **kwargs):
        q = latents.flatten(1)
        return {"features": q}, 2 * q, "example_objective", 1.

    def predict(self, dit, state, cond):
        assert not torch.is_grad_enabled()
        return dit(state["features"])


def test_new_family_uses_existing_controller_without_solver_changes():
    model = nn.Sequential(LoRALinear(nn.Linear(1, 1, bias=False)))
    layer = model[0]
    layer.base.weight.data.zero_()
    layer.add("lora", 1, 1., True, A=torch.ones(1, 1), B=torch.zeros(1, 1))
    model.eval()
    backend = FamilyBackend(_network(model, ExampleDriver(), {"0": layer}), device="cpu")
    bank = [backend.make_case(torch.tensor([[[[float(i+1)]]]]), {}, source_id=str(i), seed=i) for i in range(6)]
    base = backend.read_factor("0")
    r = solve_cycle(base, [torch.ones_like(base)], bank[:2], bank[2:4], bank[4:],
                    backend.predictor("0"), step=.01, radius=3., gate=LossGate(.01, .02))
    assert r.accepted and abs(float(r.factor.item()) - 2) < .001
    assert torch.equal(backend.read_factor("0"), base)
    assert backend.targets()[0].block == "example-block"
    foreign = FamilyBackend(_network(model, ExampleDriver(), {"0": layer}), device="cpu")
    with pytest.raises(ValueError, match="another model session"):
        foreign.predict(bank[0])
    with pytest.raises(ValueError, match="native"):
        backend.predict(bank[0], target_name="0", candidate=base.double())


def test_unsupported_family_fails_closed():
    model = nn.Linear(1, 1).eval()
    backend = FamilyBackend(_network(model, FamilyDriver()), device="cpu")
    with pytest.raises(NotImplementedError, match="not implemented"):
        backend.make_case(torch.ones(1, 1, 1, 1), {}, source_id="x", seed=0)


def test_weighted_solver_respects_family_loss_weights():
    # First two calibration samples have conflicting ideal coefficients. The
    # family weights should strongly favor the second sample.
    from dataclasses import replace
    model = nn.Sequential(LoRALinear(nn.Linear(1, 1, bias=False)))
    layer = model[0]
    layer.base.weight.data.zero_()
    layer.add("lora", 1, 1., True, A=torch.ones(1, 1), B=torch.zeros(1, 1))
    model.eval()
    backend = FamilyBackend(_network(model, ExampleDriver(), {"0": layer}), device="cpu")
    bank = [backend.make_case(torch.ones(1, 1, 1, 1), {}, source_id=str(i), seed=i) for i in range(6)]
    bank[0] = replace(bank[0], target=torch.zeros_like(bank[0].target), loss_weight=1.)
    bank[1] = replace(bank[1], loss_weight=99.)
    b = backend.read_factor("0")
    result = solve_cycle(b, [torch.ones_like(b)], bank[:2], bank[2:4], bank[4:],
                         backend.predictor("0"), step=.01, radius=3., gate=LossGate(.01, .02))
    assert result.accepted and abs(result.factor.item() - 1.98) < .001
