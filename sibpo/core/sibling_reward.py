"""Sibling-paired reward (Eq. 4) and the leave-one-out baseline (Eq. 5)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .esp import esp, inv_binom


@dataclass
class SiblingRewardOut:
    reward: torch.Tensor  # [..., G]
    omega: torch.Tensor   # [..., G]
    rho: torch.Tensor     # [..., G]


def default_order(G: int, lam: float) -> int:
    """Largest order supported by the siblings (Section 4.1)."""
    return G - 1 if lam == 0 else G - 2


def sibling_paired_reward(
    K: torch.Tensor,
    k_y: torch.Tensor,
    M: int | None = None,
    lam: float = 1.0,
    order_weights: torch.Tensor | None = None,
) -> SiblingRewardOut:
    """Eq. (4) with optional smooth order warmup weights w_0..w_M."""
    K = K.to(torch.float64)
    k_y = k_y.to(torch.float64)
    G = K.shape[-1]
    if G < 2:
        raise ValueError("need at least two generations per group")
    if M is None:
        M = default_order(G, lam)
    if M > G - 1:
        raise ValueError(f"M={M} exceeds the G-1={G-1} siblings available for omega")
    if lam != 0 and M > G - 2:
        raise ValueError(f"M={M} exceeds the G-2={G-2} siblings available for rho")

    eye = torch.eye(G, dtype=torch.bool, device=K.device)
    D = (1.0 - K).masked_fill(eye, 0.0)

    c1 = inv_binom(G - 1, M, K.device)
    if order_weights is not None:
        c1 = c1 * order_weights[: M + 1].to(device=K.device, dtype=torch.float64)
    e1 = esp(D, M)
    omega = (e1 * c1).sum(-1)

    if lam != 0:
        if G < 3:
            raise ValueError("the sibling term needs G >= 3")
        D2 = D.unsqueeze(-2).expand(*D.shape[:-1], G, G).clone()
        D2 = D2.masked_fill(eye, 0.0)
        c2 = inv_binom(G - 2, M, K.device)
        if order_weights is not None:
            c2 = c2 * order_weights[: M + 1].to(device=K.device, dtype=torch.float64)
        e2 = esp(D2, M)
        inner = (e2 * c2).sum(-1)
        Koff = K.masked_fill(eye, 0.0)
        rho = (Koff * inner).sum(-1) / (G - 1)
    else:
        rho = torch.zeros_like(omega)

    reward = k_y * omega - lam * rho
    return SiblingRewardOut(reward=reward, omega=omega, rho=rho)


def _leave_one_out_order(G_minus: int, M: int, lam: float) -> int:
    return min(M, default_order(G_minus, lam))


def loo_sibling_baseline(
    K: torch.Tensor,
    k_y: torch.Tensor,
    M: int | None = None,
    lam: float = 1.0,
    order_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eq. (5): b_g = mean_{j != g} r_j^{(-g)}, Eq. (4) evaluated without x_g."""
    K = K.to(torch.float64)
    k_y = k_y.to(torch.float64)
    G = K.shape[-1]
    if M is None:
        M = default_order(G, lam)
    if G - 1 < (3 if lam != 0 else 2):
        return torch.zeros_like(k_y)
    M_loo = _leave_one_out_order(G - 1, M, lam)
    ow_sub = order_weights[: M_loo + 1] if order_weights is not None else None
    out = torch.empty_like(k_y)
    idx_all = torch.arange(G, device=K.device)
    for g in range(G):
        keep = idx_all[idx_all != g]
        K_sub = K.index_select(-1, keep).index_select(-2, keep)
        ky_sub = k_y.index_select(-1, keep)
        r_sub = sibling_paired_reward(K_sub, ky_sub, M_loo, lam, order_weights=ow_sub).reward
        out[..., g] = r_sub.mean(-1)
    return out


def mean_of_others(r: torch.Tensor) -> torch.Tensor:
    G = r.shape[-1]
    return (r.sum(-1, keepdim=True) - r) / (G - 1)
