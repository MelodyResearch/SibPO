"""Matching kernels kappa(a, b) in [0, 1] with kappa(a, a) = 1 (Section 3.1).

* ``indicator`` – finite outcome cells (every video readout in the paper).
* ``gaussian``  – decoded robot futures; the bandwidth sigma is FIXED before
  training (median L2 between base-model siblings on 200 training histories,
  Appendix B).  A bandwidth computed from the current group breaks the
  unbiasedness of omega/rho (Appendix A.5), so we never do that here.
* ``one_minus_dist`` – kappa = 1 - d / d_max, the energy-score kernel quoted
  below Eq. (4) for M = 0.
"""
from __future__ import annotations

import torch


def indicator_kernel(a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """a: [..., G] integer cells, b: [..., H] integer cells -> [..., G, H]."""
    b = a if b is None else b
    return (a.unsqueeze(-1) == b.unsqueeze(-2)).to(torch.float64)


def pairwise_l2(x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    """x: [..., G, D], y: [..., H, D] -> [..., G, H] Euclidean distances (float64)."""
    y = x if y is None else y
    x = x.to(torch.float64)
    y = y.to(torch.float64)
    return torch.cdist(x, y)


def gaussian_kernel(dist: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        raise ValueError("sigma must be positive and fixed before training")
    return torch.exp(-dist.to(torch.float64) ** 2 / (2.0 * sigma**2))


def one_minus_dist_kernel(dist: torch.Tensor, d_max: float) -> torch.Tensor:
    return (1.0 - dist.to(torch.float64) / d_max).clamp(0.0, 1.0)


def build_group_kernels(
    gen: torch.Tensor,
    rec: torch.Tensor,
    kind: str = "indicator",
    sigma: float | None = None,
    d_max: float | None = None,
):
    """Return (K [..., G, G], k_y [..., G]).

    gen: [..., G] cells (indicator) or [..., G, D] vectors (gaussian / one_minus_dist)
    rec: [...]   cell                or [..., D]   vector of the recorded future
    """
    if kind == "indicator":
        K = indicator_kernel(gen)
        k_y = (gen == rec.unsqueeze(-1)).to(torch.float64)
        return K, k_y
    dist_gg = pairwise_l2(gen)
    dist_gy = pairwise_l2(gen, rec.unsqueeze(-2)).squeeze(-1)
    if kind == "gaussian":
        assert sigma is not None, "gaussian kernel needs the pre-computed bandwidth"
        return gaussian_kernel(dist_gg, sigma), gaussian_kernel(dist_gy, sigma)
    if kind == "one_minus_dist":
        assert d_max is not None
        return one_minus_dist_kernel(dist_gg, d_max), one_minus_dist_kernel(dist_gy, d_max)
    raise ValueError(f"unknown kernel {kind}")


def kernel_from_distances(dist_gg: torch.Tensor, dist_gy: torch.Tensor, kind: str, sigma=None, d_max=None):
    """Same as :func:`build_group_kernels` when distances are precomputed
    (e.g. L1+LPIPS distances of decoded robot futures)."""
    if kind == "gaussian":
        return gaussian_kernel(dist_gg, sigma), gaussian_kernel(dist_gy, sigma)
    if kind == "one_minus_dist":
        return one_minus_dist_kernel(dist_gg, d_max), one_minus_dist_kernel(dist_gy, d_max)
    raise ValueError(kind)
