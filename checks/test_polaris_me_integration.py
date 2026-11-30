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
