"""WIP promotion checks: separate choices, bounded execution and checkpoint continuation."""
import copy
import pytest
import torch
from fizgig.training.optimizers import create_optimizer, available_optimizers, PAIR_OPTIMIZERS, owns_its_rate

def make_pairs():
    gen = torch.Generator().manual_seed(42)
    return [(torch.nn.Parameter(torch.randn(4, 12, generator=gen)),
             torch.nn.Parameter(torch.zeros(16, 4))) for _ in range(5)]

def test_factory_and_reference_default():
    assert "polaris_me" in available_optimizers(probe=False)
    assert "polaris_me" in PAIR_OPTIMIZERS
    ref, _ = create_optimizer("polora", make_pairs(), .02, "compile=False")
    opt, label = create_optimizer("polaris_me", make_pairs(), .02)
    assert ref.chunk_memory_mib == 0
    assert opt.chunk_memory_mib == 128
    assert owns_its_rate(opt)
    assert label == "polaris_me"

def test_bounded_resume():
    pairs = make_pairs()
    opt, _ = create_optimizer("polaris_me", pairs, .02, "chunk_memory_mib=0.01 compile=False")
    gen = torch.Generator().manual_seed(88)
    def grads(pairs):
        for a,b in pairs:
            a.grad = torch.randn(a.shape, generator=gen)
            b.grad = torch.randn(b.shape, generator=gen)
    for _ in range(3):
        grads(pairs); opt.step()
    other = [tuple(torch.nn.Parameter(p.detach().clone()) for p in pair) for pair in pairs]
    restored, _ = create_optimizer("polaris_me", other, .02, "chunk_memory_mib=0.01 compile=False")
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    grads(pairs)
    for pair, rhs in zip(pairs, other):
        for p,q in zip(pair, rhs):
            q.grad = p.grad.clone()
    opt.step(); restored.step()
    for pair, rhs in zip(pairs, other):
        for p,q in zip(pair, rhs):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

def test_invalid_budget_fails_closed():
    with pytest.raises(ValueError):
        create_optimizer("polaris_me", make_pairs(), .02, "chunk_memory_mib=-1")


@pytest.mark.parametrize("lr,momentum", [(False, False), (True, False), (False, True), (True, True)])
def test_polaris_trial_update_and_resume(lr, momentum):
    args = f"trial_lr={lr} trial_momentum={momentum}"
    pairs = make_pairs()
    opt, _ = create_optimizer("polaris_me", pairs, .02, args)

    def advance(o, ps):
        for a, b in ps:
            a.grad = torch.ones_like(a)
            b.grad = torch.ones_like(b)
        o.step()

    for _ in range(29):
        advance(opt, pairs)
    cloned = [tuple(torch.nn.Parameter(p.detach().clone()) for p in pair) for pair in pairs]
    resumed, _ = create_optimizer("polaris_me", cloned, .02, args)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    advance(opt, pairs)
    advance(resumed, cloned)
    for original, restored in zip(pairs, cloned):
        for a, b in zip(original, restored):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a, b)
    if lr or momentum:
        assert vars(opt.trial) == vars(resumed.trial)
        assert opt.trial.factor == (1.03 if lr else 1.)
        assert opt.trial.beta == pytest.approx(.91 if momentum else .9)
    else:
        assert opt.trial is None


def test_trial_momentum_noncollinear_and_layout():
    pairs = make_pairs()
    opt, _ = create_optimizer("polaris_me", pairs, .02, "trial_momentum=True")
    for i in range(1, 31):
        for a, b in pairs:
            a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
            if i == 30:
                a.grad[:, 0] = -1.
        prior = opt.pair_state[0]["M_A"].clone()
        grad = pairs[0][0].grad.clone()
        opt.step()
    assert opt.trial.beta == pytest.approx(.91)
    torch.testing.assert_close(opt.pair_state[0]["M_A"], .91 * prior + .09 * grad)
    corrupt = opt.state_dict()
    del corrupt["polora"]["pairs"][0]["Q"]
    with pytest.raises(ValueError, match="layout"):
        opt.load_state_dict(corrupt)


@pytest.mark.parametrize("momentum", [False, True])
def test_abd_resume_between_capture_and_measurement(momentum):
    args = f"trial_abd=True trial_momentum={momentum}"
    pairs = make_pairs()
    opt, _ = create_optimizer("polaris_me", pairs, .02, args)

    def advance(o, ps):
        o.trial.note({"ts": [.1, .2]})
        for a, b in ps:
            a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
        o.step()

    for _ in range(3):
        advance(opt, pairs)
    assert len(opt.trial.pending) == 2
    cloned = [tuple(torch.nn.Parameter(p.detach().clone()) for p in pair) for pair in pairs]
    restored, _ = create_optimizer("polaris_me", cloned, .02, args)
    restored.load_state_dict(opt.state_dict())
    advance(opt, pairs)
    advance(restored, cloned)
    assert opt.trial.bands["0"][0] > 0
    assert opt.trial.bands == restored.trial.bands
    assert not restored.trial.pending
    for pair, other in zip(pairs, cloned):
        for p, q in zip(pair, other):
            torch.testing.assert_close(p, q)
