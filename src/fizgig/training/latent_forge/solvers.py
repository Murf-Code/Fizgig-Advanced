"""Latent Forge CPU research solvers.

All operations are forward-only; no autograd or optimizer state is used.
Solve in small adapter or edit-coordinate spaces, never in dense base weights.
"""
import math
import torch


def _cpu64(t):
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        raise ValueError("expected floating tensor")
    v = t.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(v).all():
        raise ValueError("nonfinite tensor")
    return v


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


@torch.no_grad()
def ridge_up_update(features, residual, *, scale=1.0, damping=1e-4):
    """Exact local ridge solve for fixed A and known local output residual.

    features: [samples, rank], residual: [samples, out_features].
    Returns [out_features, rank] delta B in CPU float64.
    No claim of validity for final-model residual at an internal layer.
    Objective ||scale * features @ delta_B.T - residual||^2 + damping ||delta_B||^2.
    """
    _positive(damping, "damping")
    if not math.isfinite(scale) or scale == 0:
        raise ValueError("scale must be finite and nonzero")
    q, e = _cpu64(features), _cpu64(residual)
    if q.ndim != 2 or e.ndim != 2 or q.shape[0] != e.shape[0] or not q.numel() or not e.numel():
        raise ValueError("expected nonempty aligned feature and residual matrices")
    x = q * scale
    gram = x.T @ x
    gram.diagonal().add_(damping)
    result = torch.linalg.solve(gram, x.T @ e).T.contiguous()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite ridge solution")
    return result


@torch.no_grad()
def subspace_update(response, residual, *, damping=1e-4, radius=1.0):
    """Damped least-squares update in measured edit coordinates.

    response: [number of residual components, number of edit directions].
    Residual sign is target minus baseline prediction.
    Radius clips the Euclidean coefficient norm (not the full factor norm).
    """
    _positive(damping, "damping")
    _positive(radius, "radius")
    j, e = _cpu64(response), _cpu64(residual).reshape(-1)
    if j.ndim != 2 or j.shape[0] != e.numel() or not j.numel():
        raise ValueError("response and residual dimensions disagree")
    gram = j.T @ j
    gram.diagonal().add_(damping)
    coeff = torch.linalg.solve(gram, j.T @ e)
    if not torch.isfinite(coeff).all():
        raise ValueError("nonfinite subspace solution")
    norm = float(coeff.norm())
    if norm > radius:
        coeff *= radius / norm
    return coeff


@torch.no_grad()
def directional_response(predict, base, directions, *, step=1e-3, scheme="central", sign=1):
    """Measure central or one-sided finite differences of native predictions.

    predict(factor) must be deterministic and must not mutate its argument or
    live model state. Native-dtype perturbations may round away: reject those
    directions rather than divide a silent no-op by the nominal step.
    Returns baseline and [output elements, directions] response on CPU.
    Intended only for bounded research fixtures; not a streaming GPU solver.
    """
    _positive(step, "step")
    if scheme not in ("central", "one_sided") or sign not in (-1, 1):
        raise ValueError("invalid difference scheme or sign")
    b = _cpu64(base)
    native = base.detach().cpu().clone()
    baseline = _cpu64(predict(native.clone()))
    columns = []
    for direction in directions:
        d = _cpu64(direction)
        if d.shape != b.shape or not d.numel() or d.norm() == 0:
            raise ValueError("invalid edit direction")
        if scheme == "central":
            plus = (b + step * d).to(native.dtype)
            minus = (b - step * d).to(native.dtype)
            if torch.equal(plus, minus):
                raise ValueError("perturbation rounded away in native precision")
            p, m = _cpu64(predict(plus)), _cpu64(predict(minus))
            if p.shape != baseline.shape or m.shape != baseline.shape:
                raise ValueError("prediction shape changed")
            response = (p - m) / (2 * step)
        else:
            edited = (b + sign * step * d).to(native.dtype)
            if torch.equal(edited, native):
                raise ValueError("perturbation rounded away in native precision")
            p = _cpu64(predict(edited))
            if p.shape != baseline.shape:
                raise ValueError("prediction shape changed")
            response = (p - baseline) / (sign * step)
        columns.append(response.reshape(-1))
    if not columns:
        raise ValueError("no edit directions")
    return baseline, torch.stack(columns, dim=1)


@torch.no_grad()
def combine_directions(base, directions, coefficients, *, fraction=1.0):
    """Construct a candidate factor in original dtype, without in-place writes."""
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    b = _cpu64(base).clone()
    coeff = _cpu64(coefficients)
    ds = tuple(directions)
    if coeff.ndim != 1 or not ds or len(ds) != coeff.numel():
        raise ValueError("direction count mismatch")
    for d, c in zip(ds, coeff):
        d = _cpu64(d)
        if d.shape != b.shape:
            raise ValueError("direction shape mismatch")
        b.add_(d, alpha=float(c) * fraction)
    result = b.to(base.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite native candidate")
    return result


@torch.no_grad()
def streaming_subspace_update(predict, base, directions, cases, *, step=1e-3,
                              damping=1e-4, radius=1., max_response_elements=2_000_000,
                              scheme="central"):
    """Accumulate weighted J^T J and J^T e one source at a time.

    Central or alternating-sign one-sided differences and damped normal equations,
    but response memory scales with the largest case, not the entire bank.
    The element budget bounds one dense per-case response (not model memory,
    transient copies, the input bank or direction storage).
    """
    _positive(damping, "damping")
    _positive(radius, "radius")
    _positive(step, "step")
    ds, bank = tuple(directions), tuple(cases)
    if not ds or not bank:
        raise ValueError("nonempty directions and cases required")
    k = len(ds)
    if max(c.target.numel() for c in bank) * k > max_response_elements:
        raise MemoryError("per-case response matrix exceeds configured element budget")
    gram = torch.zeros(k, k, dtype=torch.float64)
    cross = torch.zeros(k, dtype=torch.float64)
    for i, case in enumerate(bank):
        weight = float(getattr(case, "loss_weight", 1.0))
        _positive(weight, "challenge loss weight")
        target = _cpu64(case.target)
        if not target.numel():
            raise ValueError("empty target")

        def checked(factor):
            result = predict(factor, case)
            if result.shape != target.shape:
                raise ValueError("prediction and target shapes differ")
            return result

        baseline, j = directional_response(checked, base, ds, step=step,
                                           scheme=scheme, sign=1 if i % 2 == 0 else -1)
        e = (target - baseline).reshape(-1)
        w = weight / e.numel()
        gram.addmm_(j.T, j, alpha=w)
        cross.addmv_(j.T, e, alpha=w)
    gram.diagonal().add_(damping)
    coefficients = torch.linalg.solve(gram, cross)
    if not torch.isfinite(coefficients).all():
        raise ValueError("nonfinite subspace solution")
    norm = float(coefficients.norm())
    if norm > radius:
        coefficients *= radius / norm
    return coefficients


@torch.no_grad()
def random_factor_directions(base, *, count, seed):
    """Deterministic orthonormal control basis in one native factor's space.

    These are random exploration directions, not learned activation directions.
    Generate on CPU with private RNG and reject excess basis dimensions.
    At B=0 they permit additive learning, unlike attenuation of B itself.
    """
    b = _cpu64(base)
    if not isinstance(count, int) or not 1 <= count <= min(b.numel(), 32):
        raise ValueError("invalid random direction count")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    samples = torch.randn(b.numel(), count, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(samples, mode="reduced")
    return tuple(q[:, i].reshape(b.shape).contiguous() for i in range(count))
