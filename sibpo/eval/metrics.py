"""Benchmark metrics, computed from observation records (Appendix C, "Statistics").

Every function takes plain arrays / data frames of records and returns unrounded values;
``sibpo.analysis.tables`` aggregates them over units and seeds.  Where a public benchmark's
own code defines the metric differently from the paper's protocol, both are provided
(``*_official``) and the table builder reports the protocol value with the official one
next to it.

Conventions: landing frames / cells / outcomes of ``-1`` are unreadable generations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

UNREADABLE = -1


# ============================================================================== generic
def mean_pairwise_abs(x) -> float:
    """Mean |x_i - x_j| over ordered pairs i != j (O(n log n))."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 2:
        return 0.0
    i = np.arange(n)
    return float(2.0 * np.sum((2 * i - n + 1) * x) / (n * (n - 1)))


def grouped_quantile(frames, q: float) -> float:
    """Quantile of frame-quantised times, each frame k spread uniformly over (k-1, k]."""
    x = np.asarray(frames, int)
    if len(x) == 0:
        return float("nan")
    ks, c = np.unique(x, return_counts=True)
    p = c / c.sum()
    F = np.cumsum(p)
    i = int(np.searchsorted(F, q - 1e-12))
    i = min(i, len(ks) - 1)
    f_prev = F[i - 1] if i > 0 else 0.0
    return float(ks[i] - 1 + (q - f_prev) / p[i])


def grouped_iqr(frames) -> float:
    return grouped_quantile(frames, 0.75) - grouped_quantile(frames, 0.25)


def ks_ordered(gen, ref, n_total: int | None = None) -> float:
    """sup_k |F_gen(k) - F_ref(k)| over integer support; unreadable generations stay in the
    denominator of F_gen (``n_total``) and never enter its numerator."""
    gen = np.asarray(gen, int)
    ref = np.asarray(ref, int)
    n_total = len(gen) if n_total is None else n_total
    if n_total == 0:
        return 1.0
    grid = np.unique(np.concatenate([gen, ref]))
    Fg = np.searchsorted(np.sort(gen), grid, side="right") / n_total
    Fr = np.searchsorted(np.sort(ref), grid, side="right") / len(ref)
    d = np.abs(Fg - Fr).max() if len(grid) else 0.0
    # beyond the largest value F_ref = 1 and F_gen = readable fraction
    return float(max(d, 1.0 - len(gen) / n_total))


def tvd(p, q) -> float:
    return 0.5 * float(np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def spearman(x, y) -> float:
    return float(stats.spearmanr(x, y).statistic)


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.pearsonr(x, y).statistic)


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


# ============================================================================== PisaBench distribution protocol
def pisabench_frame_stats(gen: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """One pass: gen[frame_id, landing_frame] (128 rows per frame), mc[frame_id, landing_frame].

    Per frame: KS (unreadable in the denominator), IQR ratio of readable generations to the
    simulator (grouped-data quantiles), mean pairwise distances for the pooled ratio S.
    """
    sim = {f: g.landing_frame.to_numpy(int) for f, g in mc.groupby("frame_id")}
    rows = []
    for f, g in gen.groupby("frame_id"):
        lf = g.landing_frame.to_numpy(int)
        rd = lf[lf != UNREADABLE]
        s = sim[f]
        rows.append(dict(frame_id=f, ks=ks_ordered(rd, s, n_total=len(lf)),
                         iqr_ratio=grouped_iqr(rd) / grouped_iqr(s) if len(rd) else float("nan"),
                         gen_mp=mean_pairwise_abs(rd), sim_mp=mean_pairwise_abs(s),
                         unreadable=1 - len(rd) / len(lf),
                         landed_by16_gen=float(np.mean(rd <= 16)) if len(rd) else float("nan"),
                         landed_by16_sim=float(np.mean(s <= 16))))
    return pd.DataFrame(rows)


def pisabench_pass(frame_stats: pd.DataFrame) -> dict:
    fs = frame_stats
    return dict(ks=float(fs.ks.mean()), s_ratio=float(fs.gen_mp.sum() / fs.sim_mp.sum()),
                iqr_ratio_median=float(fs.iqr_ratio.median()), unreadable=float(fs.unreadable.mean()))


def pisabench_cell(per_pass: list[pd.DataFrame]) -> dict:
    """Table cell over seeds: KS = mean of pass means; IQR = median over frames of the
    seed-mean per-frame ratio; S = mean of pooled per-pass ratios."""
    ks = np.mean([p.ks.mean() for p in per_pass])
    s = np.mean([p.gen_mp.sum() / p.sim_mp.sum() for p in per_pass])
    iqr = pd.concat(per_pass).groupby("frame_id").iqr_ratio.mean().median()
    return dict(ks=float(ks), iqr_ratio=float(iqr), s_ratio=float(s))


# ============================================================================== Physion
def physion_video_stats(cont: pd.DataFrame, stimuli: pd.DataFrame) -> pd.DataFrame:
    """One pass: cont[video_id, readout_prob] (8 per video) -> per-video prediction and fair Brier."""
    g = cont.groupby("video_id").readout_prob
    v = pd.DataFrame({"pred": g.mean(), "frac_contact": g.apply(lambda s: float(np.mean(s.to_numpy() >= 0.5))),
                      "m": g.size()}).reset_index()
    v = v.merge(stimuli, on="video_id", how="left")
    y = v.true_contact.astype(float)
    f = v.frac_contact
    v["fair_brier"] = (f - y) ** 2 - f * (1 - f) / (v.m - 1)
    v["correct"] = ((v.pred >= 0.5).astype(int) == v.true_contact).astype(float)
    return v


def physion_humans(humans: pd.DataFrame) -> pd.DataFrame:
    kept = humans[humans.excluded.astype(int) == 0]
    return kept.groupby("video_id").response_contact.mean().rename("human").reset_index()


def physion_pass(vs: pd.DataFrame, humans: pd.DataFrame) -> dict:
    hm = physion_humans(humans)
    v = vs.merge(hm, on="video_id", how="left")
    pears = [pearson(g.pred, g.human) for _, g in v.groupby("scenario") if g.human.notna().sum() > 2]
    kept = humans[humans.excluded.astype(int) == 0]
    pred = dict(zip(vs.video_id, (vs.pred >= 0.5).astype(int)))
    kap = []
    for _, g in kept[kept.video_id.isin(pred)].groupby("participant_id"):
        kap.append(cohen_kappa([pred[x] for x in g.video_id], g.response_contact.astype(int)))
    return dict(fair_brier=float(vs.fair_brier.mean()), accuracy=100 * float(vs.correct.mean()),
                pearson=float(np.nanmean(pears)) if pears else float("nan"),
                kappa=float(np.mean(kap)) if kap else float("nan"))


# ============================================================================== Kubric
def kubric_n_cells(cells: pd.DataFrame) -> dict:
    return cells.groupby("family").cell.nunique().to_dict()


def kubric_scene_ks(gen_cells, ref_cells, n_cells: int) -> float:
    """KS over ordered cells 0..n_cells-1 with the unreadable cell appended last."""
    g = np.asarray(gen_cells, int)
    g = np.where(g == UNREADABLE, n_cells, g)
    return ks_ordered(g, np.asarray(ref_cells, int))


def kubric_pass(gen: pd.DataFrame, reruns: pd.DataFrame, scenes: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    nc = kubric_n_cells(cells)
    fam = dict(zip(scenes.scene_id, scenes.family))
    ref = {s: g.cell.to_numpy(int) for s, g in reruns.groupby("scene_id")}
    rows = [dict(scene_id=s, family=fam[s], ks=kubric_scene_ks(g.cell, ref[s], nc[fam[s]]),
                 unreadable=float(np.mean(g.cell.to_numpy(int) == UNREADABLE))) for s, g in gen.groupby("scene_id")]
    return pd.DataFrame(rows)


def kubric_value(scene_stats: pd.DataFrame) -> float:
    return float(scene_stats.groupby("family").ks.mean().mean())


# ============================================================================== PAWBench
def paw_scene_tvd(outcomes, ref: pd.DataFrame) -> float:
    o = np.asarray(outcomes, int)
    o = o[o != UNREADABLE]
    if len(o) == 0:
        return float("nan")
    q = ref.set_index("outcome").reference_prob
    labels = q.index.astype(int).to_numpy()
    p = np.array([np.mean(o == k) for k in labels])
    return tvd(p, q.to_numpy())


def paw_readability(passes: pd.DataFrame, models: pd.Series, threshold: float = 0.8, scope: str = "model") -> pd.DataFrame:
    """Scenes whose outcomes pass the readability threshold.

    scope='model': a scene enters a model's TVD average when the readable fraction of its
    calibration videos, pooled over all of that model's evaluation passes, is >= threshold
    (one scene set per model, so per-scene comparisons are paired).
    The official PAWEval rule (``MAX_NULL_OBSERVATIONS = 30`` of 50 per pass) corresponds to
    scope='pass', threshold=0.4.
    """
    df = passes.assign(model=passes.eval_id.map(models))
    by = ["model", "scene_id"] if scope == "model" else ["model", "eval_id", "scene_id"]
    r = df.groupby(by).outcome.apply(lambda s: float(np.mean(s.astype(int) != UNREADABLE))).rename("readable").reset_index()
    r["passes_readability"] = (r.readable >= threshold - 1e-12).astype(int)
    return r


def paw_coverage(outcomes, ref: pd.DataFrame) -> float:
    o = np.asarray(outcomes, int)
    legal = set(ref.loc[ref.reference_prob > 0, "outcome"].astype(int))
    return 100.0 * len(set(o[o != UNREADABLE]) & legal) / len(legal)


# ============================================================================== CaliBench
def calibench_scene(outcomes, ref: pd.DataFrame) -> dict:
    """Protocol mnTV of one scene: (1-u) TVD(readable incl. the impossible cell, q) + u - E[TVD_32].

    ``outcomes``: labels as strings; '-1' unreadable; any other label outside the scene's
    outcome set (e.g. 'K' or an index >= the number of outcomes) is a readable but
    impossible result, which has reference mass 0.
    Also returns the official CaliBench score_cell: (1-rho) + rho (TV - E0[n]) / (1 - E0[n]),
    where impossible readouts count as nulls (the official extractor has no such cell).
    """
    o = pd.Series(outcomes).astype(str)
    n = len(o)
    unread = o == str(UNREADABLE)
    u = float(unread.mean())
    q = ref.set_index(ref.outcome.astype(int)).reference_prob.sort_index()
    labels = [str(k) for k in q.index]
    rd = o[~unread]
    if len(rd):
        p = np.array([np.mean(rd == k) for k in labels] + [np.mean(~rd.isin(labels))])
        tv = tvd(p, np.r_[q.to_numpy(), 0.0])
    else:
        tv = 0.0
    e32 = float(ref.expected_tvd_32_calibrated.iloc[0])
    protocol = (1 - u) * tv + u - e32
    valid = o[o.isin(labels)]
    rho = len(valid) / n if n else 0.0
    if len(valid):
        ph = np.array([np.mean(valid == k) for k in labels])
        e0 = expected_tvd(len(valid), q.to_numpy())
        official = (1 - rho) + rho * (tvd(ph, q.to_numpy()) - e0) / (1 - e0)
    else:
        official = 1.0
    return dict(mntv=protocol, mntv_official=official, unreadable=u, impossible=float(np.mean(~o.isin(labels) & ~unread)))


def expected_tvd(n: int, p0) -> float:
    """E[TVD] of an n-sample empirical distribution under p0 (exact, binomial MAD per cell)."""
    if n < 1:
        return 0.0
    xs = np.arange(n + 1)
    tot = 0.0
    for pi in np.asarray(p0, float):
        tot += float(np.sum(np.abs(xs - n * pi) * stats.binom.pmf(xs, n, pi)))
    return tot / (2 * n)


# ============================================================================== single-video quality
def physics_iq_score(gen: pd.DataFrame, variance: pd.DataFrame) -> float:
    """Physics-IQ (official aggregation): IoU sub-scores as mean ratios to the physical variance,
    MSE as a difference of means, averaged, clipped to [0, 1], x100."""
    ious = ["spatial_iou", "spatiotemporal_iou", "weighted_spatial_iou"]
    r = np.mean([gen[c].mean() / variance[c].mean() for c in ious])
    d = gen["mse"].mean() - variance["mse"].mean()
    return 100.0 * float(np.clip(r - d, 0.0, 1.0))


# ============================================================================== iVideoGPT
def best_of_n(gen: pd.DataFrame, n: int, col: str = "lpips_x1e2") -> float:
    g = gen[gen.gen_idx.astype(int) < n]
    return float(g.groupby("history_id")[col].min().mean())


def real2sim(rollouts: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Success rates per policy-task pair (20 rollouts) vs SIMPLER real-robot rates."""
    sim = rollouts.groupby(["policy", "task"]).success.mean().rename("sim").reset_index()
    m = sim.merge(real, on=["policy", "task"])
    rho = [spearman(g.sim, g.real_success_rate) for _, g in m.groupby("task") if g.sim.nunique() > 1 and g.real_success_rate.nunique() > 1]
    r = rollouts.merge(real, on=["policy", "task"])
    return dict(mae=100 * float(np.abs(m.sim - m.real_success_rate).mean()),
                rho=float(np.mean(rho)) if rho else float("nan"),
                rho_pooled_pearson=pearson(m.sim, m.real_success_rate),
                brier=float(((r.success - r.real_success_rate) ** 2).mean()), pairs=m)


# ============================================================================== appendix
def gamma_u(rep: pd.DataFrame) -> dict:
    ref = rep.reference_landed_by_16.astype(int)
    df = float(np.mean(ref != rep.free_noise_landed_by_16.astype(int)))
    dt = float(np.mean(ref != rep.tied_noise_landed_by_16.astype(int)))
    return dict(D_free=df, D_tied=dt, gamma_u=df - dt, share=(df - dt) / df if df > 0 else float("nan"))


def readout_error_vs_annotators(ann: pd.DataFrame) -> float:
    agree = ann[ann.annotator_1 == ann.annotator_2]
    return float(np.mean(agree.training_readout != agree.annotator_1))
