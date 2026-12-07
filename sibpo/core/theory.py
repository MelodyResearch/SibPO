"""Closed forms and exact enumerations behind Sections 3.2, 5 and Appendix A.

Everything in the "Theory" columns of Table 2 and the numbers quoted in
Appendix A is produced by this module (see ``scripts/theory_tables.py``):

* w_M, W_M (= integral of w_M), V_M (= integral of p w_M) and the Bregman
  divergence D_M(Q||P) whose negative gradient is the SibPO update (Eq. 3).
* Stationary frequencies p* of every reward-family member for a binary
  outcome, and the restoring update at p = 0.95 relative to M = 0, lam = 1.
* Exact enumeration of group compositions for estimators whose baseline
  depends on x_g (group mean, mean of others, group std) -- Proposition 2.
* The success-count (MaxRL) maximiser via its KKT conditions q_a w_M(p_a) = mu.
* The shared-noise bias for k(u) = sigmoid(c + a u)   (Appendix A.6, Eq. S7).
* Judge-noise optimum of Corollary S1.
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy import optimize

# ---------------------------------------------------------------------------
# scalar building blocks
# ---------------------------------------------------------------------------

def w(p, M: int):
    """Truncated inverse frequency, Eq. (2)."""
    p = np.asarray(p, dtype=np.float64)
    return sum((1.0 - p) ** m for m in range(M + 1))


def W(p, M: int):
    """Antiderivative of w_M (phi'_M, up to a constant)."""
    p = np.asarray(p, dtype=np.float64)
    return -sum((1.0 - p) ** (m + 1) / (m + 1) for m in range(M + 1))


def V(p, M: int):
    """Antiderivative of p * w_M(p) = 1 - (1-p)^{M+1}."""
    p = np.asarray(p, dtype=np.float64)
    return p + (1.0 - p) ** (M + 2) / (M + 2)


def phi(p, M: int):
    """Separable convex function with phi'' = w_M (Appendix A.2)."""
    p = np.asarray(p, dtype=np.float64)
    return sum((1.0 - p) ** (m + 2) / ((m + 1) * (m + 2)) for m in range(M + 1))


def bregman(q, p, M: int) -> float:
    """D_M(Q || P) over outcome cells.  M = 0 -> Brier/2... M -> inf -> KL."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.sum(phi(q, M) - phi(p, M) - W(p, M) * (q - p)))


def objective(q, p, M: int, lam: float) -> float:
    """F of Eq. (6) for independent siblings."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.sum(q * W(p, M) - lam * V(p, M)))


# ---------------------------------------------------------------------------
# binary outcome: expected update, stationary point, restoring force
# ---------------------------------------------------------------------------

def expected_update_binary(p: float, q: float, M: int, lam: float) -> float:
    """dF/dp for two cells with P(1) = p (Eq. 3 projected on the simplex)."""
    return float(w(p, M) * (q - lam * p) - w(1 - p, M) * ((1 - q) - lam * (1 - p)))


def stationary_binary(q: float, M: int, lam: float, eps: float = 1e-12) -> float:
    f = lambda p: expected_update_binary(p, q, M, lam)  # noqa: E731
    lo, hi = eps, 1 - eps
    flo, fhi = f(lo), f(hi)
    if flo <= 0 and fhi <= 0:
        return 0.0
    if flo >= 0 and fhi >= 0:
        return 1.0
    return float(optimize.brentq(f, lo, hi, xtol=1e-14))


def stationary_binary_m0(q: float, lam: float) -> float:
    """Eq. (8): p* = clip(1/2 + (q - 1/2)/lam)."""
    if lam == 0:
        return 1.0 if q > 0.5 else 0.0
    return float(np.clip(0.5 + (q - 0.5) / lam, 0.0, 1.0))


def restoring_update(q: float, M: int, lam: float, p: float = 0.95) -> float:
    """'Rest.' column of Table 2: update at p relative to M = 0, lam = 1."""
    ref = expected_update_binary(p, q, 0, 1.0)
    return expected_update_binary(p, q, M, lam) / ref


# ---------------------------------------------------------------------------
# exact enumeration of binary groups for any estimator (Proposition 2)
# ---------------------------------------------------------------------------

def enumerate_binary_update(p: float, q: float, G: int, adv_cfg) -> float:
    """E[A_0 * d/dp log P(a_0)] by exact enumeration over (a_0, n, y).

    ``adv_cfg`` is an :class:`sibpo.core.advantages.AdvantageConfig` with
    scale in {'none', 'group_std'} (the running scale is a batch constant and
    only rescales the update).  Uses the *training code* to compute the
    advantages so theory and implementation cannot drift apart.
    """
    import torch

    from .advantages import AdvantageConfig, compute_advantages

    cfg = AdvantageConfig(**{**adv_cfg.__dict__})
    if cfg.scale == "running":
        cfg.scale = "none"
    cfg.clip = None
    total = 0.0
    for a0 in (0, 1):
        pa = p if a0 == 1 else 1 - p
        score = (1.0 / p) if a0 == 1 else (-1.0 / (1 - p))
        for n in range(G):  # number of ones among the other G-1
            pn = comb(G - 1, n) * p**n * (1 - p) ** (G - 1 - n)
            outs = [a0] + [1] * n + [0] * (G - 1 - n)
            a = torch.tensor(outs)
            K = (a[:, None] == a[None, :]).double()
            for y, py in ((1, q), (0, 1 - q)):
                k_y = (a == y).double()
                d_y = 1.0 - k_y
                out = compute_advantages(
                    cfg, K=K[None], k_y=k_y[None], d_y=d_y[None], external=k_y[None]
                )
                total += pa * pn * py * float(out.advantages[0, 0]) * score
    return total


def stationary_binary_enumerated(q: float, G: int, adv_cfg, eps: float = 1e-6) -> float:
    f = lambda p: enumerate_binary_update(p, q, G, adv_cfg)  # noqa: E731
    lo, hi = eps, 1 - eps
    if f(lo) * f(hi) > 0:
        return 1.0 if f(0.5) > 0 else 0.0
    return float(optimize.brentq(f, lo, hi, xtol=1e-10))


# ---------------------------------------------------------------------------
# success-count member (lam = 0): KKT maximiser over many cells
# ---------------------------------------------------------------------------

def _w_inverse(target: float, M: int) -> float:
    """p in [0, 1] with w_M(p) = target, target in [1, M + 1]."""
    if target >= M + 1:
        return 0.0
    if target <= 1:
        return 1.0
    return float(optimize.brentq(lambda p: w(p, M) - target, 0.0, 1.0, xtol=1e-14))


def success_count_maximizer(q, M: int) -> np.ndarray:
    """argmax_P sum_a q_a W_M(p_a) on the simplex (Appendix A.2, KKT)."""
    q = np.asarray(q, dtype=np.float64)

    def total(mu):
        return sum(_w_inverse(mu / qa, M) if qa > 0 else 0.0 for qa in q) - 1.0

    lo, hi = 1e-12, (M + 1) * q.max()
    mu = optimize.brentq(total, lo, hi, xtol=1e-15)
    p = np.array([_w_inverse(mu / qa, M) if qa > 0 else 0.0 for qa in q])
    return p / p.sum()


def ks_discrete(p, q) -> float:
    """KS distance between two pmfs on ordered cells."""
    return float(np.max(np.abs(np.cumsum(p) - np.cumsum(q))))


# ---------------------------------------------------------------------------
# shared initial noise (Appendix A.6, Eq. S7)
# ---------------------------------------------------------------------------

def shared_noise_stationary(q: float, a: float, M: int, lam: float = 1.0, n_nodes: int = 200) -> float:
    """Model k(u) = sigmoid(c + a u), u ~ N(0, 1), trainable c.

    F(c) = E_u[ q W_M(k) + (1-q) W_M(1-k) - lam (V_M(k) + V_M(1-k)) ]  (Eq. 7 / Prop. 1.2)
    Returns the pooled frequency p* = E_u k(u) at the maximiser.
    """
    x, wts = np.polynomial.hermite_e.hermegauss(n_nodes)
    wts = wts / wts.sum()

    def k(c):
        return 1.0 / (1.0 + np.exp(-(c + a * x)))

    def negF(c):
        kk = np.clip(k(c), 1e-15, 1 - 1e-15)
        val = q * W(kk, M) + (1 - q) * W(1 - kk, M) - lam * (V(kk, M) + V(1 - kk, M))
        return -float(np.sum(wts * val))

    res = optimize.minimize_scalar(negF, bounds=(-20, 20), method="bounded", options={"xatol": 1e-12})
    return float(np.sum(wts * k(res.x)))


# ---------------------------------------------------------------------------
# judge accuracy (Corollary S1)
# ---------------------------------------------------------------------------

def judge_shift_limit(q: float, eps_model: float, eps_data: float) -> float:
    """beta -> 0 limit of Eq. (S3): p* - q."""
    return (eps_data - eps_model) * (1 - 2 * q) / (1 - 2 * eps_model)


def judge_optimum_single(logit_ref: float, q: float, eps_model: float, eps_data: float, beta: float) -> float:
    """Eq. (S2) for single comparison under a KL penalty."""
    return logit_ref + (1 - 2 * eps_model) * (1 - 2 * eps_data) * (2 * q - 1) / beta


def judge_optimum_sibling(logit_ref: float, q: float, eps_model: float, eps_data: float, beta: float, M: int) -> float:
    """Solve Eq. (S3) for logit p*."""
    qt = eps_data + (1 - 2 * eps_data) * q

    def f(lp):
        p = 1 / (1 + np.exp(-lp))
        pt = eps_model + (1 - 2 * eps_model) * p
        rhs = logit_ref + (1 - 2 * eps_model) / beta * (w(pt, M) + w(1 - pt, M)) * (qt - pt)
        return lp - rhs

    return float(optimize.brentq(f, -40, 40))
