"""Scores used during training-time selection and the two-level bootstrap of every interval.

Benchmark metrics (KS with unreadable generations in the denominator, grouped-data IQR,
pooled dispersion ratio, Physion / Kubric / PAWBench / CaliBench / Physics-IQ / Real2Sim)
live in ``sibpo.eval.metrics`` and are computed from records by ``sibpo.analysis.tables``.

* Energy score of readout cells: validation criterion of the hyper-parameter selection.
* Two-level bootstrap: resample units (frames / scenes / videos / policy-task pairs) and
  training seeds, 10,000 draws on unrounded values, 95% percentile intervals.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .metrics import grouped_iqr, ks_ordered, mean_pairwise_abs, pearson, spearman, tvd  # noqa: F401


def fair_brier_binary(preds, outcome: int) -> float:
    """Fair Brier score of an ensemble of m binary forecasts against the outcome (0/1).

    BS_fair = (pbar - y)^2 - pbar (1 - pbar) / (m - 1),  pbar = mean of the m binary readouts.
    """
    p = np.asarray(preds, float)
    m = len(p)
    pbar = p.mean()
    return float((pbar - outcome) ** 2 - (pbar * (1 - pbar) / (m - 1) if m > 1 else 0.0))


def fair_brier_multiclass(cells, outcome: int, n_cells: int) -> float:
    cells = np.asarray(cells, int)
    m = len(cells)
    p = np.bincount(cells, minlength=n_cells) / m
    y = np.eye(n_cells)[outcome]
    return float(((p - y) ** 2).sum() - ((p * (1 - p)).sum() / (m - 1) if m > 1 else 0.0))


def energy_score_cells(cells, outcome: int) -> float:
    """Validation criterion for hyper-parameter selection: E 1[X != Y] - 1/2 E 1[X != X']."""
    cells = np.asarray(cells, int)
    m = len(cells)
    e_xy = np.mean(cells != outcome)
    e_xx = (np.sum(cells[:, None] != cells[None, :]) / (m * (m - 1))) if m > 1 else 0.0
    return float(e_xy - 0.5 * e_xx)


# ---------------------------------------------------------------------------
# two-level bootstrap
# ---------------------------------------------------------------------------
def two_level_bootstrap(values: np.ndarray, n_boot: int = 10000, seed: int = 0, ci: float = 0.95, stat=np.mean):
    """values [n_seeds, n_units] -> (point, lo, hi): resample seeds, then units."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    S, U = v.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, S, S)
        u = rng.integers(0, U, U)
        out[b] = stat(v[np.ix_(s, u)])
    a = (1 - ci) / 2
    return float(stat(v)), float(np.quantile(out, a)), float(np.quantile(out, 1 - a))


def paired_difference_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0, ci: float = 0.95):
    """CI of mean(a) - mean(b) for two methods evaluated on the same units.

    a, b: [n_seeds, n_units].  Units are resampled jointly (paired), seeds independently per method.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    Sa, U = a.shape
    Sb = b.shape[0]
    out = np.empty(n_boot)
    for k in range(n_boot):
        u = rng.integers(0, U, U)
        out[k] = a[rng.integers(0, Sa, Sa)][:, u].mean() - b[rng.integers(0, Sb, Sb)][:, u].mean()
    al = (1 - ci) / 2
    return float(a.mean() - b.mean()), float(np.quantile(out, al)), float(np.quantile(out, 1 - al))
