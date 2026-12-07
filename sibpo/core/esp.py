"""Elementary symmetric polynomials of (masked) miss probabilities.

Eq. (4) of the paper needs, for every generation g of a group of G siblings,

    e_m({1 - K_gj}_{j != g})              m = 0..M      (for omega_g)
    e_m({1 - K_gk}_{k != g, j})           m = 0..M      (for rho_g, one per partner j)

We compute them with the product of linear factors prod_k (1 + d_k t)
(Appendix B, "Procedure"), which is O(n * M) per polynomial.  Entries that are
left out of a product are simply set to d_k = 0 because (1 + 0 t) = 1, so one
masked tensor op covers the whole group and all leave-one-out variants.

All computations are done in float64: G <= 32 in every experiment and the
reward must be exact enough for the unit tests that reproduce Figures 2/3.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import torch


def esp(vals: torch.Tensor, max_order: int) -> torch.Tensor:
    """Elementary symmetric polynomials e_0..e_M of the last axis of ``vals``.

    Args:
        vals: [..., n] tensor of values (miss probabilities in [0, 1]).
              Values set to 0 do not contribute (masked out).
        max_order: M, the highest order to return.

    Returns:
        [..., M + 1] tensor with e_0 = 1.
    """
    if max_order < 0:
        raise ValueError("max_order must be >= 0")
    vals = vals.to(torch.float64)
    shape = vals.shape[:-1]
    e = vals.new_zeros(*shape, max_order + 1)
    e[..., 0] = 1.0
    for k in range(vals.shape[-1]):
        d = vals[..., k : k + 1]
        # new e_m = e_m + d * e_{m-1}; RHS is evaluated before assignment.
        e = torch.cat([e[..., :1], e[..., 1:] + d * e[..., :-1]], dim=-1)
    return e


@lru_cache(maxsize=None)
def _inv_binom_row(n: int, max_order: int) -> tuple[float, ...]:
    """1 / C(n, m) for m = 0..M, with 0 where C(n, m) = 0 (m > n)."""
    out = []
    for m in range(max_order + 1):
        c = comb(n, m)
        out.append(1.0 / c if c > 0 else 0.0)
    return tuple(out)


def inv_binom(n: int, max_order: int, device=None) -> torch.Tensor:
    return torch.tensor(_inv_binom_row(n, max_order), dtype=torch.float64, device=device)


def truncated_inverse_frequency(p: torch.Tensor | float, M: int):
    """w_M(p) = sum_{m=0}^M (1 - p)^m = (1 - (1 - p)^{M+1}) / p   (Eq. 2)."""
    p = torch.as_tensor(p, dtype=torch.float64)
    q = 1.0 - p
    return sum(q**m for m in range(M + 1))
