from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fizgig.families.lora import LoRALinear
from fizgig.krea2.lora_edit_probe import DiscoveryPair, EditCase, search_lora_edits
from fizgig.training.lora_edit import LossGate


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.mlp = nn.Module()
        for parent, name in ((self.attn, "wo"), (self.mlp, "down")):
            base = nn.Linear(2, 2, bias=False)
            base.weight.data.zero_()
            base.requires_grad_(False)
            layer = LoRALinear(base)
            layer.add("candidate", 1, 1., True,
                      A=torch.tensor([[1., 0.]]), B=torch.tensor([[1.], [0.]]))
            setattr(parent, name, layer)

    def forward(self, x):
        return self.attn.wo(x) + self.mlp.down(x)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock()])
        self.config = SimpleNamespace(patch=1)
        self.blocks_to_swap = 0


class TinyDriver:
    global_replay = False

    def __init__(self, fail_confirmation=False, throw_trial=False):
        self.fail_confirmation = fail_confirmation
        self.throw_trial = throw_trial
        self.calls = []

    def loss_at(self, model, latent, noise, t, cond):
        assert not torch.is_grad_enabled()
        val = float(latent.flatten()[0])
        self.calls.append(val)
        x = latent.reshape(1, 1, 2)
        pred = model.blocks[0](x)
        if self.throw_trial and val == 5. and model.blocks[0].attn.wo.adapters["candidate"][1].weight[0, 0] < 1:
            raise RuntimeError("injected trial failure")
        target = 2 * x if self.fail_confirmation and val == 6. else torch.zeros_like(x)
        return (pred - target).square().mean()


def case(val, source):
    latent = torch.tensor([[[[float(val)]], [[0.]]]])
    return EditCase(source, latent, torch.zeros_like(latent), .5,
                    {"hidden_states": torch.zeros(1, 1, 1, 2), "attention_mask": torch.ones(1, 1, dtype=torch.bool)})


def run(model, driver):
    return search_lora_edits(driver, model, adapter_name="candidate",
                             discovery=[DiscoveryPair(case(1, "a"), case(2, "b")),
                                        DiscoveryPair(case(3, "c"), case(4, "d"))],
                             selection=[case(5, "e")], confirmation=[case(6, "f")],
                             blocks=[0], strengths=(.05, .10),
                             gate=LossGate(min_mean_gain=.01, max_case_regression=.02))


def test_confirmed_edit_is_returned_but_model_unchanged():
    model = TinyModel().eval()
    state = {n: t.clone() for n, t in model.state_dict().items()}
    driver = TinyDriver()
    report, candidate = run(model, driver)
    assert report["accepted"] and report["strength"] == .10
    assert candidate is not None and len(candidate["edited"]) == 2
    assert driver.calls.count(6.) == 2  # one baseline and one selected candidate
    assert all(torch.equal(t, state[n]) for n, t in model.state_dict().items())
    assert not model.blocks[0]._forward_hooks
    assert all(p.grad is None for p in model.parameters())


def test_confirmation_rejects_without_trying_second_candidate():
    model = TinyModel().eval()
    driver = TinyDriver(fail_confirmation=True)
    report, candidate = run(model, driver)
    assert not report["accepted"] and candidate is None
    assert not report["confirmation"]["passed"]
    assert driver.calls.count(6.) == 2


def test_exception_restores_weights_and_hooks():
    model = TinyModel().eval()
    state = {n: t.clone() for n, t in model.state_dict().items()}
    with pytest.raises(RuntimeError, match="injected"):
        run(model, TinyDriver(throw_trial=True))
    assert all(torch.equal(t, state[n]) for n, t in model.state_dict().items())
    assert not model.blocks[0]._forward_hooks


def test_real_tiny_krea2_forward_only_probe():
    from test_krea2_global_replay import _tiny_dit
    from fizgig.krea2.driver import Krea2Driver
    model = _tiny_dit(layers=2)
    for parent, name in ((model.blocks[0].attn, "wo"), (model.blocks[0].mlp, "down")):
        base = getattr(parent, name)
        layer = LoRALinear(base)
        layer.add("candidate", 2, 2., True)
        layer.adapters["candidate"][1].weight.data.fill_(.01)
        setattr(parent, name, layer)
    model.eval()
    g = torch.Generator().manual_seed(11)

    def real_case(i):
        z = torch.randn(1, 2, 4, 4, generator=g)
        e = torch.randn(z.shape, generator=g)
        return EditCase(str(i), z, e, .5,
                        {"hidden_states": torch.randn(1, 3, 1, 16, generator=g),
                         "attention_mask": torch.tensor([[True, True, False]])})

    cases = [real_case(i) for i in range(6)]
    state = {n: t.clone() for n, t in model.state_dict().items()}
    report, candidate = search_lora_edits(Krea2Driver(), model, adapter_name="candidate",
                                        discovery=[DiscoveryPair(*cases[:2]), DiscoveryPair(*cases[2:4])],
                                        selection=[cases[4]], confirmation=[cases[5]],
                                        blocks=[0], strengths=(.05,), gate=LossGate(min_mean_gain=2.))
    assert len(report["discovery"]) == 2
    assert report["selection_attempts"] and not report["accepted"] and candidate is None
    assert all(torch.equal(t, state[n]) for n, t in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
