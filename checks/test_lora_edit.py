import pytest
import torch

from fizgig.training.lora_edit import (
    LossGate, attenuate_output, check_disjoint_sources, contrast_direction, paired_gate,
)


def test_paper_projection_on_adapter_matches_dense_reference():
    g = torch.Generator().manual_seed(9)
    a = torch.randn(3, 7, generator=g, dtype=torch.float64)
    b = torch.randn(5, 3, generator=g, dtype=torch.float64)
    u = torch.randn(5, generator=g, dtype=torch.float64)
    old = b.clone()
    u /= u.norm()
    result = attenuate_output(b, u, .05)
    expected = (torch.eye(5, dtype=torch.float64) - .05 * u[:, None] @ u[None, :]) @ b @ a
    assert torch.allclose(result @ a, expected, atol=1e-12, rtol=1e-12)
    assert torch.equal(b, old)
    assert result.shape == b.shape
    delta = result - b
    expected_delta = -.05 * u[:, None] * (u @ b)[None, :]
    assert torch.allclose(delta, expected_delta, atol=1e-12, rtol=1e-12)
    # Subtraction of nearby matrices can introduce full-rank roundoff.
    # Bound it by the scale of the original operands, not of their difference.
    tol = 32 * torch.finfo(b.dtype).eps * max(b.shape) * max(b.norm().item(), result.norm().item())
    assert torch.linalg.matrix_rank(delta, atol=tol, rtol=0) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_native_precision_and_noop(dtype):
    b = torch.tensor([[2., 3.], [4., 5.]], dtype=dtype)
    u = torch.tensor([1., 0.])
    assert torch.equal(attenuate_output(b, u, 0), b)
    found = attenuate_output(b, u, .25)
    assert found.dtype == b.dtype and found.device.type == "cpu"
    assert torch.equal(found, torch.tensor([[1.5, 2.25], [4., 5.]], dtype=dtype))
    assert torch.equal(found, attenuate_output(b, -u, .25))
    assert torch.equal(b, torch.tensor([[2., 3.], [4., 5.]], dtype=dtype))


def test_matched_contrast_and_invalid_inputs():
    good = torch.tensor([[1., 3.], [4., 9.]])
    bad = good + torch.tensor([0., 2.])
    assert torch.equal(contrast_direction(good, bad), torch.tensor([0., 1.], dtype=torch.float64))
    with pytest.raises(ValueError, match="no usable"):
        contrast_direction(good, good)
    with pytest.raises(ValueError, match="output coordinates"):
        attenuate_output(good, torch.ones(3), .05)
    with pytest.raises(ValueError, match="strength"):
        attenuate_output(good, torch.ones(2), 1.)
    with pytest.raises(ValueError, match="nonfinite"):
        attenuate_output(good, torch.tensor([float("nan"), 1.]), .05)


def test_gate_rejects_average_gain_that_hides_individual_regression():
    gate = LossGate(min_mean_gain=.01, max_case_regression=.02)
    assert paired_gate([1., 2.], [.9, 1.9], gate)["passed"]
    assert not paired_gate([1., 2.], [1.1, 1.], gate)["passed"]
    assert not paired_gate([1., 2.], [1., 2.], gate)["passed"]
    with pytest.raises(ValueError):
        paired_gate([1.], [float("nan")], gate)
    check_disjoint_sources(["a", "b"], ["c"], ["d"])
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint_sources(["a"], ["b"], ["a"])
