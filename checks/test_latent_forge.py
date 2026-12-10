"""CPU qualification of the first Latent Forge mathematical architecture."""
import pytest
import torch

from fizgig.training.latent_forge.challenges import challenge, split_source_ids
from fizgig.training.latent_forge.solvers import (
    ridge_up_update, subspace_update, directional_response, combine_directions,
)
from fizgig.training.latent_forge.controller import solve_cycle
from fizgig.training.lora_edit import LossGate


def test_challenge_exact_target_and_private_rng():
    z = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    state = torch.random.get_rng_state().clone()
    a = challenge(z, source_id="one", seed=12, sigma=.25)
    b = challenge(z, source_id="one", seed=12, sigma=.25)
    assert torch.equal(a.noisy, b.noisy) and torch.equal(a.target, b.target)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(a.noisy - .25 * a.target, z)
    ids = [str(i) for i in range(20)]
    splits = split_source_ids(ids, seed=8)
    assert splits == split_source_ids(ids[::-1], seed=8)
    assert sorted(sum(splits.values(), [])) == sorted(ids)


def test_exact_ridge_recovers_missing_up_factor_from_zero():
    g = torch.Generator().manual_seed(3)
    q = torch.randn(48, 4, generator=g, dtype=torch.float64)
    truth = torch.randn(7, 4, generator=g, dtype=torch.float64)
    delta = ridge_up_update(q, .5 * q @ truth.T, scale=.5, damping=1e-9)
    torch.testing.assert_close(delta, truth, atol=1e-8, rtol=1e-8)


def test_nonlinear_directional_response():
    b = torch.tensor([[.2, -.3]], dtype=torch.float64)
    dirs = [torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]])]
    def predict(factor):
        assert not torch.is_grad_enabled()
        return torch.tanh(factor)
    desired = torch.tensor([[.4, -.1]], dtype=torch.float64)
    baseline, j = directional_response(predict, b, dirs, step=1e-5)
    torch.testing.assert_close(j, torch.diag((1-baseline.square()).flatten()), atol=1e-9, rtol=1e-9)
    coeff = subspace_update(j, desired - baseline, damping=1e-8)
    candidate = combine_directions(b, dirs, coeff)
    with torch.no_grad():
        assert (predict(candidate)-desired).norm() < .1 * (baseline-desired).norm()
    assert torch.equal(b, torch.tensor([[.2, -.3]], dtype=torch.float64))


def test_reject_rounded_perturbation_and_bad_shape():
    with pytest.raises(ValueError, match="rounded away"):
        directional_response(lambda b: b, torch.ones(1, dtype=torch.bfloat16),
                             [torch.ones(1)], step=1e-9)
    with pytest.raises(ValueError, match="dimensions"):
        subspace_update(torch.ones(3, 2), torch.ones(4))
    with pytest.raises(ValueError, match="nonfinite"):
        ridge_up_update(torch.tensor([[float("nan")]]), torch.ones(1, 1))


def _fixture_bank():
    # sigma=0: clean is visible, independent sampled noise contributes
    # irreducible target variation. Average many tokens per source.
    return [challenge((torch.linspace(-3, 3, 256) * (1 + .01*i) + .03*i).reshape(-1, 1),
                      source_id=str(i), seed=100+i, sigma=0.)
            for i in range(18)]


def test_teacher_free_learning_from_zero_output_adapter():
    bank = _fixture_bank()
    base = torch.zeros(1, 1, dtype=torch.float64)
    direction = torch.ones_like(base)
    def predict(factor, case):
        assert not torch.is_grad_enabled()
        return case.noisy.double() @ factor.T
    result = solve_cycle(base, [direction], bank[:10], bank[10:14], bank[14:], predict,
                         radius=2., gate=LossGate(.01, .02))
    assert result.accepted
    assert abs(result.factor.item() + 1) < .08
    assert result.confirmation["relative_gain"] > .6
    assert base.item() == 0.


def test_confirm_reject_restores_native_factor_and_no_second_trial():
    bank = _fixture_bank()
    base = torch.zeros(1, 1, dtype=torch.float32)
    visits = []
    def predict(factor, case):
        if int(case.source_id) >= 14:
            visits.append(case.source_id)
            return -case.noisy @ factor.T
        return case.noisy @ factor.T
    result = solve_cycle(base, [torch.ones_like(base)], bank[:10], bank[10:14], bank[14:], predict,
                         radius=2., gate=LossGate(.01, .02))
    assert not result.accepted and torch.equal(result.factor, base)
    assert result.confirmation is not None
    assert len(visits) == 8  # exactly one baseline + one winner per confirmation case


def test_cycle_fail_closed_on_source_leak_and_response_budget():
    bank = _fixture_bank()
    base = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="overlap"):
        solve_cycle(base, [torch.ones_like(base)], bank[:10], bank[9:14], bank[14:], lambda b,c: c.noisy)
    with pytest.raises(MemoryError):
        solve_cycle(base, [torch.ones_like(base)], bank[:10], bank[10:14], bank[14:], lambda b,c: c.noisy,
                    max_response_elements=1)


def test_cycle_rejects_wrong_prediction_layout_even_with_equal_element_count():
    bank = _fixture_bank()
    with pytest.raises(ValueError, match="shapes differ"):
        solve_cycle(torch.zeros(1, 1), [torch.ones(1, 1)], bank[:10], bank[10:14], bank[14:],
                    lambda b,c: c.noisy.T)
