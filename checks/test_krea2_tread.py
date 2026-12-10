import copy

import pytest
import torch

from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.tread import TokenRoute, make_route, restore_rows
from test_krea2_global_replay import _tiny_dit


def test_route_generator_is_reproducible_and_private():
    state = torch.random.get_rng_state().clone()
    a = make_route(start=1, end=3, image_tokens=16, keep_count=8, seed=42)
    b = make_route(start=1, end=3, image_tokens=16, keep_count=8, seed=42)
    assert a == b
    assert torch.equal(state, torch.random.get_rng_state())
    a.validate(4, 16)
    assert a.joint_indices(2, "cpu").tolist() == list(a.keep) + [16, 17]
    with pytest.raises(ValueError, match="grid"):
        a.validate(4, 12)
    with pytest.raises(ValueError, match="unique"):
        TokenRoute(1, 3, 16, (1, 1)).validate(4, 16)


def test_restoration_passes_bypass_and_active_gradients():
    x = torch.arange(8., requires_grad=True)
    original = x.reshape(1, 4, 2)
    ix = torch.tensor([0, 2])
    result = restore_rows(original, original.index_select(1, ix) * 3, ix)
    assert result.flatten().tolist() == [0., 3., 2., 3., 12., 15., 6., 7.]
    result.sum().backward()
    assert x.grad.tolist() == [3., 3., 1., 1., 3., 3., 1., 1.]


def inputs():
    g = torch.Generator().manual_seed(42)
    latent = torch.randn(1, 2, 4, 4, generator=g)
    noise = torch.randn(latent.shape, generator=g)
    cond = {"hidden_states": torch.randn(1, 3, 1, 16, generator=g),
            "attention_mask": torch.tensor([[True, True, False]])}
    return latent, noise, torch.tensor([.5]), cond


def test_full_route_is_bit_exact_standard_loss_and_gradients():
    model = _tiny_dit(layers=4).train()
    other = copy.deepcopy(model)
    driver = Krea2Driver()
    args = inputs()
    route = make_route(start=1, end=3, image_tokens=16, keep_count=16, seed=3)
    a = driver.loss_at(model, *args)
    b = driver.loss_at(other, *args, tread_route=route)
    assert torch.equal(a, b)
    a.backward()
    b.backward()
    for x, y in zip(model.parameters(), other.parameters()):
        if x.requires_grad:
            assert torch.equal(x.grad, y.grad)


def test_partial_route_gradient_checkpointing_parity():
    model = _tiny_dit(layers=4).train()
    checkpointed = copy.deepcopy(model)
    checkpointed.enable_gradient_checkpointing()
    driver = Krea2Driver()
    route = make_route(start=1, end=3, image_tokens=16, keep_count=8, seed=42)
    args = inputs()
    a = driver.loss_at(model, *args, tread_route=route)
    b = driver.loss_at(checkpointed, *args, tread_route=route)
    assert torch.isfinite(a)
    assert torch.allclose(a, b, rtol=2e-3, atol=2e-3)
    a.backward()
    b.backward()
    for x, y in zip(model.parameters(), checkpointed.parameters()):
        if x.requires_grad:
            assert x.grad is not None and y.grad is not None
            assert torch.isfinite(x.grad).all()
            assert torch.allclose(x.grad, y.grad, rtol=2e-2, atol=2e-3)


def test_explicit_route_rejected_in_eval_and_replay():
    model = _tiny_dit(layers=4)
    driver = Krea2Driver()
    route = make_route(start=1, end=3, image_tokens=16, keep_count=8, seed=42)
    with pytest.raises(ValueError, match="training-only"):
        driver.loss_at(model, *inputs(), tread_route=route)
    driver.set_options({"training_method": "global_replay"})
    with pytest.raises(ValueError, match="Standard"):
        driver.loss_at(model.train(), *inputs(), tread_route=route)
