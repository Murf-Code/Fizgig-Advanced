"""LoRA-TSD - tangent-space spectral descent for LoRA pairs.

Adapted from https://github.com/brain-lab-research/LoRA-TSD (src/optimizers/lora_tsd.py, commit e6ef0e16; a fork
of dimativator/LoRA-TSD), MIT License, Copyright (c) 2026 Dmitrii Andriianov - the licence is in
docs/THIRD_PARTY_NOTICES.md.

Each LoRA's down (A, r x n) and up (B, m x r) train together: the factors' gradients rebuild the weight gradient's
projection onto the tangent space of rank-r matrices at W = B A, a few rounds of matrix-sign (Newton-Schulz on a
small QR core) and re-projection turn it into a steepest-descent step under the spectral norm, and that step is
split back into dA and dB. The scaled, stored adapter change is checked against max_delta_norm (Frobenius) per pair per step.

Changes from the reference: trimmed to the update itself (its diagnostics, logging and lr_A / lr_B schedulers
removed); one learning rate per pair in the group's "lr" (the reference's lr_A), so Fizgig's scheduler and
Adaptive LR move it as for any optimizer; the reference config's defaults (momentum 0.95, 5 ball iterations,
5 Newton-Schulz steps, max_delta_norm 0.1, norm balancing on); and a start for a zero factor (Fizgig's addition):
a LoRA's up starts at zero, where the tangent space is undefined, so until both factors are non-zero the zero one
steps alone by a rank-controlled polar update. A small-adapter warm phase avoids an early singular factor split.

magnitude_scale (Fizgig's addition, as PoLoRA's): multiplies every step and its cap alike, so a bigger magnitude
isn't swallowed by max_delta_norm. 1.0 is the reference's step. Adaptive LR and per-image LR move the group's "lr",
so the step is lr x magnitude_scale and the effective size is magnitude_scale x image x adaptive, as with PoLoRA.
Every log_every steps one log line gives the magnitude, the average weight change a pair and how many hit the cap.

Experimental tangent controls adapted from Grok Round 10 (credit: independent audit and CPU tests).
The warm branch retains the group LR; tangent LR scale, per-pair decay, optional rank-truncated SVD polar,
and factor-space signal budget act only in the tangent branch. Defaults preserve the old update.
The budget is not gauge invariant; use unbalanced matched arms for the initial experiment.

Round 11 (experimental, opt-in; defaults unchanged): budget="snr_inv" measures signal and noise of the weight
gradient's tangent projection P_T(G) through r x r contractions only, so it is invariant to every factor gauge
(B, A) -> (B M, M^-1 A), M in GL(r), including scalar balancing mid-run. Its statistics are device tensors (no host
synchronisation per pair). budget_fast_beta adds a fast noise EMA (noise estimate = max of fast and slow) so a jump in
gradient noise lowers the budget within a few steps; budget_max caps the factor (a trainer may lower it, e.g. on a
rising validation loss); momentum_transport="inspan" (Round 12) carries both momentum buffers to the new factors with r x r maps after every
update (generalising the scalar balancing transport), and "tangent" also refills the cross blocks each buffer can supply; warm_metric="weight" takes the warm-up step in the weight metric
so it no longer depends on the factor gauge. tangent_hysteresis < 1 keeps a pair that has entered the tangent phase there until
||BA|| falls below tangent_hysteresis x 2 x cap (1.0 = the original warm test).
Invariance condition (Round 12): the snr_inv noise term is always gauge-invariant; its momentum term is invariant when
the buffers lie in the factors' range, which holds automatically for full-rank factors (within the 1e-6 Gram cutoff).
Round 13 (all opt-in): no momentum transport on a step whose factors did not change (rejected or zero update);
momentum_transport="inspan_keep" transports only the in-range part and keeps the out-of-range remainder;
tangent_clip > 0 clips all pairs' gradients together on the gauge-invariant norm sqrt(sum ||P_T(G_i)||^2) (a trainer
should then skip its own factor-space clip: see clips_internally); budget_power p uses f**p; tangent_diagnostics also
records each pair's rank state and now runs only on logging steps (its eigh calls synchronise on CUDA).
"""

from __future__ import annotations

import logging
import math

import torch
from torch.optim import Optimizer



@torch.no_grad()
def _ns_sq(T: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalisation of a small square matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = T / (T.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        X = a * X + (b * A + c * A @ A) @ X
    return X


@torch.no_grad()
def _svd_polar(T, rank_tau):
    """FP64 core polar with a numerical-rank cutoff; no dense weight matrix."""
    U, S, Vh = torch.linalg.svd(T.double())
    tol = float(rank_tau) * S.max().clamp_min(1e-300)
    return ((U * (S > tol).to(U.dtype)) @ Vh).to(T.dtype)


_TANGENT_DEFAULTS = dict(tangent_lr_scale=1.0, polar="ns", polar_rank_tau=1e-3, tangent_decay="none",
                         tangent_horizon=0, tangent_floor=0.0, budget="none", budget_min=0.05, budget_beta=0.99,
                         budget_fast_beta=0.0, budget_max=1.0, tangent_hysteresis=1.0,
                         momentum_transport="none", warm_metric="factor", tangent_diagnostics=False,
                         tangent_clip=0.0, budget_power=1.0)
_BUDGETS = ("none", "snr", "cos", "snr_inv")


def _check_tangent_options(o):
    if not (math.isfinite(o["tangent_lr_scale"]) and o["tangent_lr_scale"] >= 0):
        raise ValueError("tangent_lr_scale must be finite and >= 0")
    if o["polar"] not in ("ns", "svd") or o["tangent_decay"] not in ("none", "linear", "rsqrt") or o["budget"] not in _BUDGETS:
        raise ValueError("invalid TSD polar, tangent decay or budget")
    if not (0 < o["polar_rank_tau"] < 1):
        raise ValueError("polar_rank_tau must be in (0, 1)")
    if o["tangent_decay"] != "none" and not o["tangent_horizon"] > 0:
        raise ValueError("a tangent decay needs tangent_horizon > 0")
    if not (0 <= o["tangent_floor"] <= 1 and 0 < o["budget_min"] <= 1 and 0 < o["budget_beta"] < 1):
        raise ValueError("invalid tangent floor, budget minimum or budget beta")
    fb, bm, h = o.get("budget_fast_beta", 0.0), o.get("budget_max", 1.0), o.get("tangent_hysteresis", 1.0)
    if not (0 <= fb < 1 and o["budget_min"] <= bm <= 1 and 0 < h <= 1):
        raise ValueError("budget_fast_beta in [0, 1), budget_min <= budget_max <= 1, tangent_hysteresis in (0, 1]")
    if o.get("momentum_transport", "none") not in ("none", "inspan", "inspan_keep", "tangent"):
        raise ValueError("momentum_transport must be 'none', 'inspan', 'inspan_keep' or 'tangent'")
    tc, bp = o.get("tangent_clip", 0.0), o.get("budget_power", 1.0)
    if not (math.isfinite(tc) and tc >= 0 and math.isfinite(bp) and 0 < bp <= 4):
        raise ValueError("tangent_clip must be finite and >= 0 (0 = off); budget_power in (0, 4]")
    if o.get("warm_metric", "factor") not in ("factor", "weight"):
        raise ValueError("warm_metric must be 'factor' or 'weight'")


def _decay_factor(kind, k, horizon, floor):
    if kind == "linear":
        f = 1.0 - k / horizon
    elif kind == "rsqrt":
        f = 1.0 / math.sqrt(1.0 + k / horizon)
    else:
        return 1.0
    return max(float(floor), f)


@torch.no_grad()
def _tangent_energy(GA, GB, A, BtB_i, AAt_i):
    """||P_T(G)||_F^2 (times s^2) of the weight gradient G whose factor images are GA = s B^T G, GB = s G A^T.

    P_T(G) = P_U G + G P_V - P_U G P_V, with P_U, P_V the projectors on col(B), row(A). Its squared norm is
    <GA GA^T, (B^T B)^+> + <GB^T GB, (A A^T)^+> - <(B^T B)^+ K (A A^T)^+, K>, K = GA A^T (= s B^T G A^T): r x r
    contractions only, no m x n matrix. Under (B, A) -> (B M, M^-1 A): GA -> M^T GA, GB -> GB M^-T,
    (B^T B)^+ -> M^-1 (B^T B)^+ M^-T, (A A^T)^+ -> M^T (A A^T)^+ M, K -> M^T K M^-T, so every trace is unchanged.
    Returns a 0-dim FP64 device tensor (no host synchronisation)."""
    ga, gb = GA.double(), GB.double()
    Bi, Ai = BtB_i.double(), AAt_i.double()
    K = ga @ A.double().T
    e = (ga @ ga.T * Bi).sum() + (gb.T @ gb * Ai).sum() - ((Bi @ K @ Ai) * K).sum()
    return e.clamp_min(0.0)


@torch.no_grad()
def _proj_T_factored(L, R, U_B, V_A):
    """The tangent projector applied to L @ R, kept in factored form."""
    C = U_B.t() @ L
    D = R @ V_A
    L_new = torch.cat([U_B, L @ D], dim=1)
    R_new = torch.cat([C @ R - (C @ D) @ V_A.t(), V_A.t()], dim=0)
    return L_new, R_new


@torch.no_grad()
def _spd_inv(M: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Inverse of a small symmetric PSD matrix (a factor's Gram), as a pseudo-inverse when it is rank-deficient.

    A factor can be short of full rank - a layer fed a single vector (a modulation layer) has a rank-1 weight
    gradient, so its up leaves the zero start rank 1 - and a plain inverse then fails. Directions whose eigenvalue
    is below eps times the largest (never below float32's resolution) are dropped, so the step stays in the
    factor's own span; a full-rank Gram gets its ordinary inverse."""
    M = 0.5 * (M + M.t())
    evals, evecs = torch.linalg.eigh(M.double())
    tol = max(float(eps), 1e-6) * evals.abs().max().clamp_min(1e-30)
    inv = torch.where(evals > tol, 1.0 / evals.clamp_min(tol), torch.zeros_like(evals))
    return ((evecs * inv) @ evecs.t()).to(M.dtype)


# Research-branch repairs inspired by Grok's independent audits and reproduction
# package (rounds 1 and 2, 2026-11-25); integration and conservative stored-step
# acceptance implemented for Fizgig. No claim of GPU speed or diffusion quality.
@torch.no_grad()
def _factor_geometry(F, eps):
    """F is tall; return masked column basis and Gram pseudoinverse.

    Fixed-width zero columns avoid arbitrary QR completion directions and
    preserve the same numerical rank threshold in both operations.
    """
    v, root, inverse = _compact_factor_geometry(F, eps)
    return _restore_factor_basis(F, v, root), inverse


@torch.no_grad()
def _compact_factor_geometry(F, eps):
    f = F.double()
    gram = f.T @ f
    ev, v = torch.linalg.eigh((gram + gram.T) * 0.5)
    tol = max(float(eps), 1e-6) * ev.abs().max().clamp_min(1e-30)
    keep = ev > tol
    inv = torch.where(keep, ev.clamp_min(tol).reciprocal(), 0.0)
    return v, inv.sqrt(), ((v * inv) @ v.T).to(F.dtype)


@torch.no_grad()
def _restore_factor_basis(F, v, root):
    return ((F.double() @ v) * root).to(F.dtype)


@torch.no_grad()
def _rank_polar(g, eps):
    """Truncated polar factor, using only the small Gram in FP64."""
    transpose = g.shape[0] < g.shape[1]
    f = g.T if transpose else g
    # Compute polar in the same eigenbasis (separate helper avoids arbitrary
    # completion and avoids the BF16 NS noise amplification on low-rank input).
    x = f.double()
    gram = x.T @ x
    ev, v = torch.linalg.eigh((gram + gram.T) * 0.5)
    tol = max(float(eps), 1e-6) * ev.abs().max().clamp_min(1e-30)
    invroot = torch.where(ev > tol, ev.clamp_min(tol).rsqrt(), 0.0)
    out = ((x @ v) * invroot) @ v.T
    return (out.T if transpose else out).to(g.dtype)


@torch.no_grad()
def _product_norm(left, right):
    """Frobenius norm of a factored product, without materializing it.

    Use QR rather than cancellation-prone Gram contractions for the finite
    stored-step acceptance check. FP64 is a correctness-first research choice.
    """
    rl = torch.linalg.qr(left.double(), mode="r").R
    rr = torch.linalg.qr(right.double().T, mode="r").R
    return (rl @ rr.T).norm()


@torch.no_grad()
def _stored_change(A, B, an, bn):
    da = an.double() - A.double()
    db = bn.double() - B.double()
    return _product_norm(torch.cat((bn.double(), db), dim=1),
                         torch.cat((da, A.double()), dim=0))


@torch.no_grad()
def _bounded_candidate(A, B, da, db, cap, balance, zero_eps):
    """Conservative path-safe cap plus stored-dtype acceptance, including balance.

    Triangle bound: t*||B da+db A|| + t^2*||db da|| <= cap. It may
    underuse the cap when the terms cancel, but cannot jump a forbidden
    interval as a naive quartic root finder can. Retry after rounding, and
    leave factors unchanged if no safe representable candidate is found.
    """
    p = float(_product_norm(torch.cat((B.double(), db.double()), 1),
                           torch.cat((da.double(), A.double()), 0)))
    q = float(_product_norm(db, da))
    if not (math.isfinite(p) and math.isfinite(q)):
        raise FloatingPointError("nonfinite LoRA-TSD proposed update")
    t = min(1.0, 2*cap/(p + math.sqrt(p*p+4*q*cap))) if p+q else 1.0
    for _ in range(12):
        an = A + (da*t).to(A.dtype)
        bn = B + (db*t).to(B.dtype)
        c = None
        if balance:
            na, nb = float(an.float().norm()), float(bn.float().norm())
            if min(na, nb) >= zero_eps and math.isfinite(na+nb):
                c = math.sqrt(nb/na)
                # Use one stored scalar on both sides; verify actual result.
                ct = torch.as_tensor(c, dtype=A.dtype, device=A.device)
                if float(ct) > 0 and math.isfinite(float(ct)):
                    c = float(ct)
                    an, bn = an * ct, bn / ct.to(B.dtype)
                else:
                    c = None
        if torch.isfinite(an).all() and torch.isfinite(bn).all():
            actual = float(_stored_change(A, B, an, bn))
            if math.isfinite(actual) and actual <= cap:
                return an, bn, c, actual, t < 1.0
            # If balancing itself causes rounding drift, try the unbalanced
            # candidate before shrinking the update. No momentum transport then.
            if c is not None:
                an, bn = A + (da*t).to(A.dtype), B + (db*t).to(B.dtype)
                actual = float(_stored_change(A, B, an, bn))
                if math.isfinite(actual) and actual <= cap:
                    return an, bn, None, actual, t < 1.0
        t *= 0.5
    return A, B, None, 0.0, True


def _host_list(xs):
    """Floats from a mix of Python numbers and 0-dim tensors, with at most one device synchronisation."""
    ts = [x for x in xs if torch.is_tensor(x)]
    if not ts:
        return [float(x) for x in xs]
    dev = ts[0].device
    return torch.stack([x.to(dev, torch.float64) if torch.is_tensor(x) else torch.tensor(float(x), dtype=torch.float64, device=dev)
                        for x in xs]).tolist()


@torch.no_grad()
def _range_residuals(mA, mB, A, B, eps):
    """Measurement only (Round 12). Gauge-invariant out-of-range energies of the factor momenta:
    eps_A^2 = ||(I - P) C m_A||^2, C = (A A^T)^(1/2), P = projector on the occupied eigenspace of C B^T B C
    (= min over Y in range(B^T) of ||A^T (m_A - Y)||^2), and the mirror eps_B^2 with D = (B^T B)^(1/2).
    r x r FP64 work plus O(r^2 (m + n)) products; returns 0-dim device tensors (no host synchronisation)."""
    a, b, ma, mb = A.double(), B.double(), mA.double(), mB.double()
    ga, gb = a @ a.T, b.T @ b

    def root_and_proj(G, H):
        ev, v = torch.linalg.eigh((G + G.T) * 0.5)
        Cr = (v * ev.clamp_min(0.0).sqrt()) @ v.T
        K = Cr @ H @ Cr
        kv, kw = torch.linalg.eigh((K + K.T) * 0.5)
        keep = (kv > max(float(eps), 1e-6) * kv.abs().max().clamp_min(1e-300)).to(kw.dtype)
        return Cr, (kw * keep) @ kw.T

    C, PA = root_and_proj(ga, gb)
    Dm, PB = root_and_proj(gb, ga)
    xa = C @ ma
    xa = xa - PA @ xa
    xb = mb @ Dm
    xb = xb - xb @ PB
    return (xa * xa).sum(), (xb * xb).sum()


@torch.no_grad()
def _rank_state(F, eps):
    """Measurement only (Round 13). Numerical rank of a tall factor's Gram at the optimizer's own cutoff, and how
    many eigenvalues sit within three decades of that cutoff (either side). 0-dim FP64 device tensors, no sync."""
    f = F.double()
    gram = f.T @ f
    ev = torch.linalg.eigvalsh((gram + gram.T) * 0.5)
    tol = max(float(eps), 1e-6) * ev.abs().max().clamp_min(1e-30)
    rank = (ev > tol).sum().double()
    near = ((ev > tol * 1e-3) & (ev <= tol * 1e3)).sum().double()
    return rank, near


@torch.no_grad()
def _gram_inv_sqrt(F, eps):
    """(F^T F)^(-1/2) of a tall factor as an r x r FP64 pseudo-inverse root (same rank cutoff as _factor_geometry)."""
    f = F.double()
    gram = f.T @ f
    ev, v = torch.linalg.eigh((gram + gram.T) * 0.5)
    tol = max(float(eps), 1e-6) * ev.abs().max().clamp_min(1e-30)
    return (v * torch.where(ev > tol, ev.clamp_min(tol).rsqrt(), 0.0)) @ v.T


class LoRATSD(Optimizer):
    """`pairs`: [(down, up)] (fizgig.training.optimizers.polora_pairs) - each pair is its own param group."""

    def __init__(self, pairs, lr: float = 5e-3, momentum: float = 0.95, ball_iters: int = 5, ns_steps: int = 5,
                 max_delta_norm: float = 0.1, ridge_eps: float = 1e-8, balance: bool = True, zero_eps: float = 1e-12,
                 magnitude_scale: float = 1.0, log_every: int = 50, tangent_lr_scale: float = 1.0,
                 polar: str = "ns", polar_rank_tau: float = 1e-3, tangent_decay: str = "none", tangent_horizon: int = 0,
                 tangent_floor: float = 0.0, budget: str = "none", budget_min: float = 0.05, budget_beta: float = 0.99,
                 budget_fast_beta: float = 0.0, budget_max: float = 1.0, tangent_hysteresis: float = 1.0,
                 momentum_transport: str = "none", warm_metric: str = "factor", tangent_diagnostics: bool = False,
                 tangent_clip: float = 0.0, budget_power: float = 1.0):
        pairs = list(pairs)
        if not pairs or any(a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                            or a.device != b.device or a.dtype != b.dtype for a,b in pairs):
            raise ValueError("LoRA-TSD requires compatible plain 2D factor pairs")
        if not math.isfinite(max_delta_norm) or max_delta_norm <= 0 or not math.isfinite(magnitude_scale) or magnitude_scale <= 0:
            raise ValueError("LoRA-TSD requires positive finite cap and magnitude")
        tangent = dict(tangent_lr_scale=float(tangent_lr_scale), polar=str(polar), polar_rank_tau=float(polar_rank_tau),
                       tangent_decay=str(tangent_decay), tangent_horizon=int(tangent_horizon),
                       tangent_floor=float(tangent_floor), budget=str(budget), budget_min=float(budget_min),
                       budget_beta=float(budget_beta), budget_fast_beta=float(budget_fast_beta),
                       budget_max=float(budget_max), tangent_hysteresis=float(tangent_hysteresis),
                       momentum_transport=str(momentum_transport), warm_metric=str(warm_metric),
                       tangent_diagnostics=bool(tangent_diagnostics), tangent_clip=float(tangent_clip),
                       budget_power=float(budget_power))
        _check_tangent_options(tangent)
        if budget != "none" and not 0 <= momentum < 1:
            raise ValueError("TSD adaptive budget requires momentum in [0, 1)")
        groups = [{"params": [a, b]} for a, b in pairs]
        self._adapter_scales = [1.0] * len(groups)
        super().__init__(groups, dict(lr=lr, momentum=momentum, ball_iters=int(ball_iters), ns_steps=int(ns_steps),
                                      max_delta_norm=max_delta_norm, ridge_eps=ridge_eps, **tangent))
        self.balance, self.zero_eps = bool(balance), zero_eps
        # an attribute, not a group key: a resumed state keeps the magnitude set now (and an older state has none)
        self.magnitude_scale = float(magnitude_scale)
        self.log_every = int(log_every or 0)
        self._step_count = 0
        self.last_stats = None           # {"step", "magnitude", "avg_change", "capped", "pairs"} at its logging steps

    def set_adapter_scales(self, scales):
        """The live model's alpha/r*strength, not stale checkpoint metadata."""
        scales = [abs(float(s)) for s in scales]
        if len(scales) != len(self.param_groups) or any(not math.isfinite(s) for s in scales):
            raise ValueError("one finite adapter scale required per LoRA pair")
        self._adapter_scales = scales

    def load_state_dict(self, state_dict):
        # Restore FP32 momentum from the serialized source rather than from
        # Optimizer's parameter-dtype cast (which can lose BF16 precision).
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for k in _TANGENT_DEFAULTS:
                group.setdefault(k, self.defaults[k])
            _check_tangent_options(group)
        for old_group, new_group in zip(state_dict["param_groups"], self.param_groups):
            for old_id, p in zip(old_group["params"], new_group["params"]):
                old = state_dict["state"].get(old_id, {}).get("momentum_buffer")
                if old is not None:
                    self.state[p]["momentum_buffer"] = old.to(device=p.device, dtype=torch.float32).clone()
                for key in ("tsd_inv_v", "tsd_inv_vf", "tsd_diag_epsA2", "tsd_diag_epsB2", "tsd_diag_momA2", "tsd_diag_momB2",
                            "tsd_diag_rankA", "tsd_diag_rankB", "tsd_diag_nearA", "tsd_diag_nearB"):       # Round 11 statistics stay FP64 (not the bf16 cast)
                    old = state_dict["state"].get(old_id, {}).get(key)
                    if old is not None:
                        self.state[p][key] = old.to(device=p.device, dtype=torch.float64).clone()

    def _buf(self, p, g, mom):
        st = self.state[p]
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros_like(g)
        # Optimizer.load_state_dict may cast momentum to the parameter dtype.
        # Restore FP32 arithmetic for BF16 parameter storage.
        if st["momentum_buffer"].dtype != g.dtype:
            st["momentum_buffer"] = st["momentum_buffer"].to(g.dtype)
        st["momentum_buffer"].mul_(mom).add_(g, alpha=1.0 - mom)
        return st["momentum_buffer"]

    @torch.no_grad()
    def _tangent_clip_prepass(self):
        """Round 13, opt-in (tangent_clip > 0): one global clip of the pairs' gradients on the gauge-invariant
        norm sqrt(sum_i ||P_T(G_i)||^2), G_i = dL/d(s_i B_i A_i), from the compact r x r contractions
        (||P_T(G_i)||^2 = _tangent_energy(A.grad, B.grad) / s_i^2). Both factor gradients of every pair are scaled
        by the same device-tensor ratio min(1, c / (norm + 1e-6)), i.e. G itself is scaled: no host sync, and the
        finite-step cap and everything after it are untouched. Returns compact rank-space geometry, keyed by id(A).
        The snr_inv branch restores bases only when needed, without another eigensolve."""
        sel = [(g, s) for g, s in zip(self.param_groups, self._adapter_scales) if g.get("tangent_clip", 0.0) > 0]
        if not sel:
            return {}
        geoms, tot = {}, None
        for group, scale in sel:
            A, B = group["params"]
            if A.grad is None or B.grad is None or scale == 0:
                continue
            A32, B32 = A.float(), B.float()
            geom = (_compact_factor_geometry(B32, group["ridge_eps"]),
                    _compact_factor_geometry(A32.T, group["ridge_eps"]))
            geoms[id(A)] = geom
            e = _tangent_energy(A.grad.float(), B.grad.float(), A32, geom[0][2], geom[1][2]) / (float(scale) ** 2)
            tot = e if tot is None else tot + e
        if tot is None:
            return geoms
        norm = tot.sqrt()
        ratio = (sel[0][0]["tangent_clip"] / (norm + 1e-6)).clamp(max=1.0)
        self.last_tangent_norm, self.last_tangent_clip_ratio = norm, ratio
        for group, scale in sel:
            A, B = group["params"]
            if id(A) in geoms:
                A.grad.mul_(ratio.to(A.grad.dtype)); B.grad.mul_(ratio.to(B.grad.dtype))
        return geoms

    @property
    def clips_internally(self):
        """True when this optimizer clips its own gradients (tangent_clip); a trainer should then skip its
        factor-space clip_grad_norm_ for these parameters (proposed hook at families/train.py:3539)."""
        return any(g.get("tangent_clip", 0.0) > 0 for g in self.param_groups)

    def _inv_geometry(self, group, A32, B32):
        """Both factors' (basis, Gram pseudo-inverse), reused by the tangent branch (same calls, same result)."""
        return _factor_geometry(B32, group["ridge_eps"]), _factor_geometry(A32.T, group["ridge_eps"])

    def _snr_inv_update(self, group, A, A32, B32, gA, gB, geom):
        """Gauge-invariant noise statistics (device tensors; the step counter is a host int)."""
        st, b2, fb = self.state[A], group.get("budget_beta", 0.99), group.get("budget_fast_beta", 0.0)
        e = _tangent_energy(gA, gB, A32, *geom)
        v = st.get("tsd_inv_v")
        st["tsd_inv_v"] = (1 - b2) * e if v is None else v * b2 + (1 - b2) * e
        if fb > 0:
            vf = st.get("tsd_inv_vf")
            st["tsd_inv_vf"] = (1 - fb) * e if vf is None else vf * fb + (1 - fb) * e
        st["tsd_inv_n"] = st.get("tsd_inv_n", 0) + 1

    def _snr_inv_factor(self, group, A, A32, mA, mB, geom):
        """f = sqrt(signal fraction) of P_T(momentum) vs EMA ||P_T(g)||^2, as a 0-dim device tensor."""
        st = self.state[A]
        n = st.get("tsd_inv_n", 0)
        lo, hi = group.get("budget_min", 0.05), group.get("budget_max", 1.0)
        beta, b2, fb = group["momentum"], group.get("budget_beta", 0.99), group.get("budget_fast_beta", 0.0)
        k = min(n, 10000)
        c = (1 - beta) / (1 + beta) * (1 + beta ** k) / (1 - beta ** k) if k else 1.0
        if n == 0 or c >= 1 - 1e-6:
            return torch.ones((), dtype=torch.float64, device=A.device).clamp(lo, hi)
        m2 = _tangent_energy(mA, mB, A32, *geom) / (1 - beta ** k) ** 2
        vhat = st["tsd_inv_v"] / (1 - b2 ** n)
        if fb > 0 and "tsd_inv_vf" in st:
            vhat = torch.maximum(vhat, st["tsd_inv_vf"] / (1 - fb ** n))
        frac = ((m2 / vhat.clamp_min(1e-300) - c) / (1 - c)).clamp(0.0, 1.0)
        bp = group.get("budget_power", 1.0)
        f = frac.sqrt() if bp == 1.0 else frac.pow(0.5 * bp)     # Round 13, opt-in: f**p (p > 1 sharpens the contrast)
        return torch.where(vhat > 0, f, torch.ones_like(frac)).clamp(lo, hi)

    def _budget_update(self, group, A, gA, gB, mA, mB):
        """Round 10 factor-space EMA of energy or directional agreement."""
        kind = group.get("budget", "none")
        if kind == "none":
            return
        st, b2 = self.state[A], group.get("budget_beta", 0.99)
        g2 = float(gA.double().pow(2).sum() + gB.double().pow(2).sum())
        if kind == "cos":
            if mA is not None:
                mg = float((mA.double() * gA.double()).sum() + (mB.double() * gB.double()).sum())
                mn = math.sqrt(float(mA.double().pow(2).sum() + mB.double().pow(2).sum()))
                cos = mg / (mn * math.sqrt(g2)) if mn > 0 and g2 > 0 else 0.0
                st["tsd_cos_ema"] = b2 * st.get("tsd_cos_ema", 0.0) + (1 - b2) * cos
                st["tsd_cos_n"] = st.get("tsd_cos_n", 0) + 1
            return
        st["tsd_v"] = b2 * st.get("tsd_v", 0.0) + (1 - b2) * g2
        st["tsd_n"] = st.get("tsd_n", 0) + 1

    def _budget_factor(self, group, A, mA, mB):
        kind = group.get("budget", "none")
        if kind == "none":
            return 1.0
        st, lo = self.state[A], group.get("budget_min", 0.05)
        b2 = group.get("budget_beta", 0.99)
        if kind == "cos":
            n = st.get("tsd_cos_n", 0)
            if n == 0:
                return 1.0
            f = st["tsd_cos_ema"] / (1 - b2 ** n)
        else:
            n = st.get("tsd_n", 0)
            if n == 0:
                return 1.0
            beta = group["momentum"]
            k = min(n, 10000)
            mhat2 = float(mA.double().pow(2).sum() + mB.double().pow(2).sum()) / (1 - beta ** k) ** 2
            vhat = st["tsd_v"] / (1 - b2 ** n)
            c = (1 - beta) / (1 + beta) * (1 + beta ** k) / (1 - beta ** k)
            if vhat <= 0 or c >= 1 - 1e-6:
                return 1.0
            f = math.sqrt(min(max((mhat2 / vhat - c) / (1 - c), 0.0), 1.0))
        return min(1.0, max(lo, f))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        mag = self.magnitude_scale
        changes, capped, warm_pairs, unchanged_pairs = [], 0, 0, 0
        budget_factors, tangent_factors, diag_rows = [], [], []
        clip_geom = self._tangent_clip_prepass()
        for group, scale in zip(self.param_groups, self._adapter_scales):
            A, B = group["params"]
            if A.grad is None and B.grad is None:
                continue
            if A.grad is None or B.grad is None:
                raise ValueError("LoRA-TSD needs both gradients or neither")
            if scale == 0:
                continue
            lr, cap = group["lr"] * mag, group["max_delta_norm"] * mag / scale
            if not math.isfinite(lr) or lr < 0 or not math.isfinite(cap) or cap <= 0:
                raise ValueError("invalid LoRA-TSD learning rate or effective cap")
            if lr == 0:
                continue
            with torch.autocast(device_type=A.device.type, enabled=False):
                A32, B32 = A.float(), B.float()
                inv = group.get("budget", "none") == "snr_inv"
                compact = clip_geom.pop(id(A), None)
                full = None
                if inv:
                    if compact is not None:
                        geom = (compact[0][2], compact[1][2])
                    else:
                        full = self._inv_geometry(group, A32, B32)
                        geom = (full[0][1], full[1][1])
                    self._snr_inv_update(group, A, A32, B32, A.grad.float(), B.grad.float(), geom)
                elif group.get("budget", "none") != "none":
                    pa, pb = self.state[A].get("momentum_buffer"), self.state[B].get("momentum_buffer")
                    self._budget_update(group, A, A.grad.float(), B.grad.float(),
                                        None if pa is None else pa.float(), None if pb is None else pb.float())
                G_A = self._buf(A, A.grad.float(), group["momentum"])
                G_B = self._buf(B, B.grad.float(), group["momentum"])
                za, zb = float(A32.norm()) < self.zero_eps, float(B32.norm()) < self.zero_eps
                if za and zb:
                    continue
                # Round 13: diagnostics only on logging steps (host-int test, no sync). Their eigh/eigvalsh calls are
                # documented CUDA synchronisations, so off-log steps must not run them at all.
                log_now = bool(self.log_every) and (self._step_count == 1 or self._step_count % self.log_every == 0)
                if group.get("tangent_diagnostics", False) and not (za or zb) and log_now:
                    stA = self.state[A]
                    stA["tsd_diag_epsA2"], stA["tsd_diag_epsB2"] = _range_residuals(G_A, G_B, A32, B32, group["ridge_eps"])
                    stA["tsd_diag_momA2"] = (((A32.double() @ A32.double().T) * (G_A.double() @ G_A.double().T)).sum())
                    stA["tsd_diag_momB2"] = (((B32.double().T @ B32.double()) * (G_B.double().T @ G_B.double())).sum())
                    stA["tsd_diag_rankA"], stA["tsd_diag_nearA"] = _rank_state(A32.T, group["ridge_eps"])
                    stA["tsd_diag_rankB"], stA["tsd_diag_nearB"] = _rank_state(B32, group["ridge_eps"])
                    diag_rows.append((stA["tsd_diag_epsA2"], stA["tsd_diag_momA2"], stA["tsd_diag_epsB2"], stA["tsd_diag_momB2"],
                                      stA["tsd_diag_rankA"], stA["tsd_diag_rankB"], stA["tsd_diag_nearA"] + stA["tsd_diag_nearB"],
                                      float(A.shape[0])))
                # Until the effective adapter is sufficiently large, one-factor
                # updates are linear and do not invert a nearly empty factor.
                hyst = group.get("tangent_hysteresis", 1.0)
                thresh = 2 * cap * (hyst if hyst != 1.0 and self.state[A].get("tsd_entered", False) else 1.0)
                warm = not za and float(_product_norm(B32,A32)) < thresh
                if za or zb or warm:
                    warm_pairs += 1
                    if group.get("warm_metric", "factor") == "weight" and not (za and zb):
                        # Round 12, opt-in: the warm step in the weight metric. dW = -lr polar(G P_V) (or
                        # -lr polar(P_U G)), whatever the factor gauge; ||dW||_F = lr sqrt(rank).
                        if za:
                            Bh = _gram_inv_sqrt(B32, group["ridge_eps"])
                            dA = -lr * (Bh @ _rank_polar((Bh @ G_A.double()).to(G_A.dtype), group["ridge_eps"]).double()).to(A32.dtype)
                            dB = torch.zeros_like(B32)
                        else:
                            Ah = _gram_inv_sqrt(A32.T, group["ridge_eps"])
                            dB = -lr * (_rank_polar((G_B.double() @ Ah).to(G_B.dtype), group["ridge_eps"]).double() @ Ah).to(B32.dtype)
                            dA = torch.zeros_like(A32)
                    elif za:
                        dA, dB = -lr * _rank_polar(G_A, group["ridge_eps"]), torch.zeros_like(B32)
                    else:
                        dA, dB = torch.zeros_like(A32), -lr * _rank_polar(G_B, group["ridge_eps"])
                    rebalance = False
                else:
                    if inv:
                        if compact is not None:
                            U_B = _restore_factor_basis(B32, *compact[0][:2])
                            V_A = _restore_factor_basis(A32.T, *compact[1][:2])
                            BtB_i, AAt_i = geom
                            full = ((U_B, BtB_i), (V_A, AAt_i))
                        else:
                            (U_B, BtB_i), (V_A, AAt_i) = full
                    else:
                        U_B, BtB_i = _factor_geometry(B32, group["ridge_eps"])
                        V_A, AAt_i = _factor_geometry(A32.T, group["ridge_eps"])
                    M = BtB_i @ (G_A @ A32.T) @ AAt_i
                    L = torch.cat([B32, G_B @ AAt_i], dim=1)
                    R = torch.cat([BtB_i @ G_A - M @ A32, A32], dim=0)
                    for _ in range(group["ball_iters"]):
                        Q_L, R_L = torch.linalg.qr(L, mode="reduced")
                        Q_R, R_R = torch.linalg.qr(R.T, mode="reduced")
                        if group.get("polar", "ns") == "svd":
                            T_orth = _svd_polar(R_L @ R_R.T, group.get("polar_rank_tau", 1e-3))
                        else:
                            T_orth = _ns_sq(R_L @ R_R.T, steps=group["ns_steps"])
                        L, R = _proj_T_factored(Q_L @ T_orth, Q_R.T, U_B, V_A)
                    st = self.state[A]
                    k = st.get("tsd_tangent_steps", 0)
                    if hyst != 1.0:
                        st["tsd_entered"] = True
                    if inv:
                        budget_factor = self._snr_inv_factor(group, A, A32, G_A, G_B, geom)
                    else:
                        budget_factor = self._budget_factor(group, A, G_A, G_B)
                    fac = (group.get("tangent_lr_scale", 1.0)
                           * _decay_factor(group.get("tangent_decay", "none"), k, group.get("tangent_horizon", 0),
                                           group.get("tangent_floor", 0.0))
                           * budget_factor)
                    if group.get("tangent_decay", "none") != "none" or group.get("budget", "none") != "none" or "tsd_tangent_steps" in st:
                        st["tsd_tangent_steps"] = k + 1
                    budget_factors.append(budget_factor)
                    tangent_factors.append(fac)
                    if inv:
                        lr = lr * fac                 # a 0-dim device tensor: no host synchronisation here
                    elif fac != 1.0:
                        lr = lr * fac
                    dB = -lr * (L @ (R @ A32.T)) @ AAt_i
                    dA = BtB_i @ (-lr * ((B32.T @ L) @ R) - (B32.T @ dB) @ A32)
                    rebalance = self.balance
                an, bn, c, actual, hit = _bounded_candidate(A, B, dA, dB, cap, rebalance, self.zero_eps)
                mt = group.get("momentum_transport", "none")
                # Round 13: no transport when the factors did not change (rejected or zero update): the maps would
                # reduce to range projections and silently drop the out-of-range part of the momentum.
                transport = mt != "none" and not (za or zb) and actual != 0.0
                if transport:
                    # Round 12, opt-in: carry the factor-space momentum to the new factors with the r x r in-span maps
                    # m_A <- B_new^T B_old (B_old^T B_old)^+ m_A, m_B <- m_B (A_old A_old^T)^+ A_old A_new^T.
                    # Exact for any in-span (GL(r), incl. the balancing scalar) factor change; the rotated-out part is
                    # unknowable without the weight-space momentum. Gauge-equivariant; no m x n and no new buffer.
                    # "tangent" also refills the cross blocks the other buffer knows: P_U-perp M P_V from m_B and
                    # P_U M P_V-perp from m_A (m x r and r x n work only); only the normal block is dropped.
                    if inv and full is None:
                        full = ((_restore_factor_basis(B32, *compact[0][:2]), geom[0]),
                                (_restore_factor_basis(A32.T, *compact[1][:2]), geom[1]))
                    gB_old, gA_old = full if inv else (_factor_geometry(B32, group["ridge_eps"]),
                                                       _factor_geometry(A32.T, group["ridge_eps"]))
                    U_old, Bi_old = gB_old[0].double(), gB_old[1].double()
                    V_old, Ai_old = gA_old[0].double(), gA_old[1].double()
                    TB = (bn.double().T @ B32.double()) @ Bi_old
                    TA = Ai_old @ (A32.double() @ an.double().T)
                    if mt == "inspan_keep":
                        # Round 13: transport only the in-range part and keep the out-of-range remainder as it is:
                        # m_A <- T_B m_A + (I - P_B) m_A, P_B = (B^T B)(B^T B)^+ (identity when nothing changes).
                        PBo = (B32.double().T @ B32.double()) @ Bi_old
                        PAo = Ai_old @ (A32.double() @ A32.double().T)
                        TB = TB + torch.eye(TB.shape[0], dtype=TB.dtype, device=TB.device) - PBo
                        TA = TA + torch.eye(TA.shape[0], dtype=TA.dtype, device=TA.device) - PAo
                    if mt == "tangent":
                        mA0 = self.state[A]["momentum_buffer"].double(); mB0 = self.state[B]["momentum_buffer"].double()
                        fillA = (bn.double().T @ (mB0 - U_old @ (U_old.T @ mB0))) @ (Ai_old @ A32.double())
                        fillB = (B32.double() @ Bi_old) @ ((mA0 - (mA0 @ V_old) @ V_old.T) @ an.double().T)
                A.copy_(an)
                B.copy_(bn)
                if transport:
                    mbA, mbB = self.state[A]["momentum_buffer"], self.state[B]["momentum_buffer"]
                    newA, newB = TB @ mbA.double(), mbB.double() @ TA
                    if mt == "tangent":
                        newA, newB = newA + fillA, newB + fillB
                    mbA.copy_(newA.to(mbA.dtype))
                    mbB.copy_(newB.to(mbB.dtype))
                elif c is not None:
                    self.state[A]["momentum_buffer"].div_(c)
                    self.state[B]["momentum_buffer"].mul_(c)
                changes.append(scale * actual)
                capped += int(hit)
                unchanged_pairs += int(actual == 0.0)
        if changes and self.log_every and (self._step_count == 1 or self._step_count % self.log_every == 0):
            lrs = [g["lr"] for g in self.param_groups]
            self.last_stats = {"step": self._step_count, "magnitude": mag, "avg_change": sum(changes) / len(changes),
                               "capped": capped, "pairs": len(changes)}
            logging.getLogger("fizgig.lora_tsd").info(
                "[lora_tsd] step %d: magnitude %.3g x LR %.3g, avg weight change a pair %.4f (cap %.3g), "
                "%d of %d pairs at the cap", self._step_count, mag, sum(lrs) / len(lrs),
                self.last_stats["avg_change"], self.param_groups[0]["max_delta_norm"] * mag, capped, len(changes))
            logging.getLogger("fizgig.lora_tsd").info(
                "[geometry-tsd] update=%d max_change=%.9g warm=%d unchanged=%d shrunk=%d pairs=%d",
                self._step_count, max(changes), warm_pairs, unchanged_pairs, capped, len(changes))
            if diag_rows:
                # measurement only: out-of-range fraction of each factor momentum, one batched transfer per log step
                W = len(diag_rows[0])
                flat = _host_list([x for row in diag_rows for x in row])
                rows = [flat[W * i:W * (i + 1)] for i in range(len(diag_rows))]
                fa = [r[0] / r[1] if r[1] > 0 else 0.0 for r in rows]
                fb_ = [r[2] / r[3] if r[3] > 0 else 0.0 for r in rows]
                # rank state per pair (Round 13): neither / A deficient / B deficient / both, and near-threshold
                st_counts = {"full": 0, "A_def": 0, "B_def": 0, "both_def": 0}
                for r in rows:
                    ad, bd = r[4] < r[7], r[5] < r[7]
                    st_counts["both_def" if ad and bd else "A_def" if ad else "B_def" if bd else "full"] += 1
                near = sum(1 for r in rows if r[6] > 0)
                logging.getLogger("fizgig.lora_tsd").info(
                    "[geometry-diag] update=%d pairs=%d epsA_frac_mean=%.6g epsA_frac_max=%.6g epsB_frac_mean=%.6g epsB_frac_max=%.6g "
                    "full=%d A_def=%d B_def=%d both_def=%d near_threshold=%d",
                    self._step_count, len(diag_rows), sum(fa) / len(fa), max(fa), sum(fb_) / len(fb_), max(fb_),
                    st_counts["full"], st_counts["A_def"], st_counts["B_def"], st_counts["both_def"], near)
            if budget_factors:
                # one batched device->host copy per logging step (snr_inv factors are device tensors)
                budget_factors, tangent_factors = _host_list(budget_factors), _host_list(tangent_factors)
                logging.getLogger("fizgig.lora_tsd").info(
                    "[geometry-tangent] update=%d pairs=%d budget_min=%.9g budget_mean=%.9g budget_max=%.9g lr_factor_mean=%.9g change_sum=%.9g",
                    self._step_count, len(budget_factors), min(budget_factors), sum(budget_factors)/len(budget_factors),
                    max(budget_factors), sum(tangent_factors)/len(tangent_factors), sum(changes))
        return loss


__all__ = ["LoRATSD"]
