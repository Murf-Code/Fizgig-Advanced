import torch
import pytest

from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.gradient_probe import ProbeInput, paired_standard_probe
from test_krea2_global_replay import _tiny_dit


def test_identical_probe_has_unit_alignment_and_preserves_weights_rng_and_grads():
    model = _tiny_dit(layers=2).train()
    driver = Krea2Driver()
    gen = torch.Generator().manual_seed(22)
    latent = torch.randn(1, 2, 4, 4, generator=gen)
    noise = torch.randn(latent.shape, generator=gen)
    cond = {"hidden_states": torch.randn(1, 3, 1, 16, generator=gen),
            "attention_mask": torch.tensor([[True, True, False]])}
    a = ProbeInput(latent, noise, .5, "image-a", "full", "noise-a")
    state = {n: p.detach().clone() for n, p in model.named_parameters()}
    rng = torch.random.get_rng_state().clone()
    result = paired_standard_probe(driver, model, cond, a, a,
                                   conditioning_id="caption-a", noise_relation="identical")
    assert result["metrics"]["global"]["cosine"] == pytest.approx(1)
    assert result["metrics"]["global"]["relative_l2"] == 0
    assert result["reference"]["image_token_grid"] == [4, 4]
    assert result["reference"]["sigma"] == .5
    assert all(p.grad is None and torch.equal(p, state[n]) for n, p in model.named_parameters())
    assert torch.equal(rng, torch.random.get_rng_state())


def test_probe_rejects_existing_gradients_and_different_source():
    model = _tiny_dit(layers=2).train()
    driver = Krea2Driver()
    x = torch.zeros(1, 2, 4, 4)
    a = ProbeInput(x, x, .5, "image-a", "full", "noise-a")
    b = ProbeInput(x, x, .5, "image-b", "full", "noise-a")
    with pytest.raises(ValueError, match="same source"):
        paired_standard_probe(driver, model, {}, a, b, conditioning_id="caption-a", noise_relation="identical")
    p = next(p for p in model.parameters() if p.requires_grad)
    p.grad = torch.ones_like(p)
    with pytest.raises(ValueError, match="no existing gradients"):
        paired_standard_probe(driver, model, {}, a, a, conditioning_id="caption-a", noise_relation="identical")
    assert p.grad is not None and p.grad.eq(1).all()
