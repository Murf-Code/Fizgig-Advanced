import pytest
import torch

from fizgig.training.gradient_profiler import compare, snapshot, update_delta


def _pair(values, names=("block0.a", "block0.b")):
    pairs = []
    for name, value in zip(names, values):
        p = torch.nn.Parameter(torch.zeros(len(value)))
        p.grad = torch.tensor(value, dtype=torch.float32)
        pairs.append((name, p))
    return pairs


def test_global_and_group_metrics_use_concatenated_vectors():
    a = snapshot(_pair(([3., 4.], [0.])))
    b = snapshot(_pair(([0., 0.], [5.])))
    r = compare(a, b, group_of=lambda n: n.split(".")[0], chunk_elements=1)
    assert r["global"]["cosine"] == 0
    assert r["global"]["relative_l2"] == pytest.approx(2**0.5)
    assert r["global"]["norm_ratio"] == 1
    assert r["groups"]["block0"] == r["global"]


def test_capture_is_independent_and_zero_norm_is_explicit():
    pairs = _pair(([1., 2.], [3.]))
    a = snapshot(pairs)
    for _, p in pairs:
        p.grad.zero_()
    b = snapshot(pairs)
    r = compare(a, b)["global"]
    assert r["cosine"] is None
    assert r["relative_l2"] == 1
    assert a.tensors["block0.a"].tolist() == [1., 2.]


def test_actual_optimizer_delta():
    pairs = _pair(([1., 2.], [3.]))
    a = snapshot(pairs, kind="weight")
    opt = torch.optim.SGD([p for _, p in pairs], lr=0.25)
    opt.step()
    b = snapshot(pairs, kind="weight")
    d = update_delta(a, b)
    assert d.tensors["block0.a"].tolist() == [-0.25, -0.5]
    assert compare(d, d)["global"]["cosine"] == pytest.approx(1)


def test_fail_closed_on_invalid_probes():
    pairs = _pair(([1.], [2.]))
    a = snapshot(pairs)
    with pytest.raises(MemoryError):
        snapshot(pairs, max_bytes=1)
    with pytest.raises(ValueError, match="coordinates"):
        compare(a, snapshot(pairs[:1]))
    pairs[0][1].grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        compare(a, snapshot(pairs))
    pairs[0][1].grad = None
    with pytest.raises(ValueError, match="missing"):
        snapshot(pairs)


def test_opposite_and_shape_mismatch():
    a = snapshot(_pair(([1., 2.], [3.])))
    b = snapshot(_pair(([-1., -2.], [-3.])))
    assert compare(a, b)["global"]["cosine"] == pytest.approx(-1)
    assert compare(a, b)["global"]["relative_l2"] == pytest.approx(2)
    with pytest.raises(ValueError, match="shape"):
        compare(a, snapshot(_pair(([1.], [3.]))))
