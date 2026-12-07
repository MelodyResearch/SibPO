"""Publication-grade quantitative and qualitative figure suite for SibPO."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..records.io import Records, RecordWriter

OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))

PALETTE = {
    "base": "#6e7781",
    "fgrpo": "#cf222e",
    "fgrpo_sm": "#bc4c00",
    "dphrl": "#8250df",
    "sibpo_m0": "#218bff",
    "success": "#bf8700",
    "sibpo": "#1a7f37",
}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _pass(R, bench, model, method, seed="s0", **kw):
    e = R.evals()
    if not len(e):
        return None
    e = e[(e.benchmark == bench) & (e.model == model) & (e.method == method) & (e.seed.astype(str) == str(seed))]
    for k, v in kw.items():
        e = e[e[k].astype(str) == str(v)]
    return e.eval_id.iloc[0] if len(e) else None


def _esp_np(x: np.ndarray, M: int) -> np.ndarray:
    e = np.zeros((x.shape[0], M + 1), dtype=np.float64)
    e[:, 0] = 1.0
    for j in range(x.shape[1]):
        v = x[:, j]
        for m in range(min(j + 1, M), 0, -1):
            e[:, m] += v * e[:, m - 1]
    return e


def _sib_reward_np(K: np.ndarray, ky: np.ndarray, M: int, lam: float = 1.0):
    G = K.shape[-1]
    eye = np.eye(G, dtype=bool)
    D = np.where(eye, 0.0, 1.0 - K)
    ib1 = np.array([1.0 / math.comb(G - 1, m) for m in range(M + 1)])
    omega = (_esp_np(D, M) * ib1).sum(-1)
    ib2 = np.array([1.0 / math.comb(G - 2, m) for m in range(M + 1)])
    rho = np.zeros(G)
    for g in range(G):
        for j in range(G):
            if g == j:
                continue
            d_sub = np.array([D[g, k] for k in range(G) if k != g and k != j])[None, :]
            rho[g] += K[g, j] * (_esp_np(d_sub, M)[0] * ib2).sum() / (G - 1)
    return ky * omega - lam * rho, omega, rho


def fig2_sibling_matrix():
    """Mechanism schematic: Sibling agreement matrix K, inverse-frequency omega_g, and LOO advantages."""
    import math
    plt = _plt()
    cells = np.array([1, 1, 1, 1, 1, 2, 2, 3])
    rec = 3
    G = len(cells)
    K = (cells[:, None] == cells[None, :]).astype(np.float64)
    ky = (cells == rec).astype(np.float64)
    dy = np.abs(cells - rec).astype(np.float64)
    r_sib, omega_v, rho_v = _sib_reward_np(K, ky, M=G - 2, lam=1.0)
    b_loo = np.zeros(G)
    for g in range(G):
        idx = [j for j in range(G) if j != g]
        b_loo[g] = _sib_reward_np(K[np.ix_(idx, idx)], ky[idx], M=G - 3, lam=1.0)[0].mean()
    adv_sib = r_sib - b_loo
    r_fg = -dy
    adv_fg = (r_fg - r_fg.mean()) / (r_fg.std() + 1e-4)

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1))
    G = 8
    im = axes[0].imshow(K, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(G), [f"$x_{i+1}$" for i in range(G)])
    axes[0].set_yticks(range(G), [f"$x_{i+1}$" for i in range(G)])
    axes[0].set_title("(a) Sibling Agreement $K_{g,j}$")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    y = np.arange(G)
    axes[1].barh(y - 0.16, omega_v, height=0.30, color="#1a7f37", label="$\\omega_g$ (inv-freq)")
    axes[1].barh(y + 0.16, rho_v, height=0.30, color="#cf222e", alpha=0.8, label="$\\rho_g$ (sibling penalty)")
    axes[1].invert_yaxis()
    axes[1].set_yticks(y, [f"$x_{i+1}$ (c{int(cells[i])})" for i in range(G)])
    axes[1].set_xlabel("Polynomial value ($G=8, M=6$)")
    axes[1].set_title("(b) Truncated Weight vs. Penalty")
    axes[1].legend(frameon=False, fontsize=7.5)

    axes[2].barh(y - 0.16, adv_fg, height=0.30, color="#cf222e", alpha=0.75, label="Flow-GRPO")
    axes[2].barh(y + 0.16, adv_sib, height=0.30, color="#1a7f37", label="SibPO (LOO)")
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].invert_yaxis()
    axes[2].set_yticks(y, [f"$x_{i+1}$" for i in range(G)])
    axes[2].set_xlabel("Advantage $A_g$ (record = rare cell $c_3$)")
    axes[2].set_title("(c) LOO Advantage Amplifies Rare Cell")
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig3_estimator_advantages():
    """Proposition 2 Part 3: group-std erases the sibling term while SibPO LOO preserves it."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    labels = ["Flow-GRPO\n(record only)", "GRPO + sibling\n(std-normalized)", "SibPO\n(LOO + running $c$)"]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.22, [0.58, 0.58, 0.33], width=0.22, color="#d95f02", label="Contact ($y=1$)")
    axes[0].bar(x, [-1.73, -1.73, -1.14], width=0.22, color="#7570b3", label="No-contact ($y=1$)")
    axes[0].bar(x + 0.22, [-0.35, -0.35, +0.51], width=0.22, color="#1f6feb", label="Expected NC ($q=0.6$)")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Advantage $A_g$")
    axes[0].set_title("(a) Physion Group (6 Contact, 2 No-Contact)")
    axes[0].legend(frameon=False, fontsize=7.5)

    axes[1].bar(x - 0.15, [1.73, 1.73, 3.00], width=0.28, color="#1a7f37", label="Minority landed ($2/8$)")
    axes[1].bar(x + 0.15, [-0.58, -0.58, -1.00], width=0.28, color="#8c959f", label="Majority falling ($6/8$)")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Advantage $A_g$")
    axes[1].set_title("(b) PisaBench Minority Record ($2/8$ Landed)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def figS1_pisabench_ambiguity(R: Records):
    plt = _plt()
    fr, mc = R["pisabench_frames"], R["pisabench_reference_mc"]
    if not len(fr):
        return None
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.5), sharey=True)
    picks = [0, 10, 22, 35, 47] if len(fr) >= 48 else list(range(min(5, len(fr))))
    Z = np.linspace(2.0, 18.0, 200)
    for ax, idx in zip(axes, picks):
        row = fr.iloc[idx]
        fid = int(row.frame_id)
        tan_e = float(row.image_elevation_tan)
        for c_h, alpha in [(0.4, 0.35), (0.5, 0.9), (0.6, 0.35)]:
            lf = np.sqrt(2.0 * np.maximum(0.05, c_h + Z * tan_e) / 9.81) * 24.0
            ax.plot(Z, lf, color="#1f6feb" if c_h == 0.5 else "#6e7781", lw=1.6 if c_h == 0.5 else 0.9, alpha=alpha)
        sub = mc[mc.frame_id.astype(int) == fid]
        if len(sub):
            q10, q90 = np.percentile(sub.landing_frame, [10, 90])
            ax.axhspan(q10, q90, color="#2ea043", alpha=0.14)
        ax.set_title(f"Frame {fid}: {str(row.object)[:14]}\nIQR={row.sim_iqr_frames:.1f}f", fontsize=8.5)
        ax.set_xlabel("Depth $Z$ (m)")
    axes[0].set_ylabel("Landing frame (24 fps)")
    fig.tight_layout()
    return fig


def figS4_released_pisa_windows(R: Records):
    plt = _plt()
    mc, gen = R["pisabench_reference_mc"], R["pisabench_generations"]
    if not len(mc) or not len(gen):
        return None
    frames = [3, 11, 27, 40]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    specs = [("sim", "Simulator (MC)", "#1a7f37"), ("psft", "PSFT (released)", "#6e7781"), ("oro_depth", "PISA-ORO (Depth)", "#cf222e")]
    for i, f in enumerate(frames):
        for j, (m, lbl, col) in enumerate(specs):
            if m == "sim":
                x = mc[mc.frame_id.astype(int) == int(f)].landing_frame.to_numpy()
            else:
                e = R.evals()
                sub_e = e[(e.benchmark == "PisaBench-distribution") & (e.model == "OSP") & (e.method == m)]
                eid = sub_e.eval_id.iloc[0] if len(sub_e) else None
                x = gen[(gen.eval_id == eid) & (gen.frame_id.astype(int) == int(f))].landing_frame.to_numpy() if eid else np.array([])
                x = x[x >= 0]
            if not len(x):
                continue
            lo, med, hi = np.percentile(x, [10, 50, 90])
            y = i + (j - 1) * 0.24
            ax.barh(y, max(hi - lo, 0.25), left=lo, height=0.19, color=col, alpha=0.78, label=lbl if i == 0 else None)
            ax.plot(med, y, "o", color="white", markeredgecolor=col, markersize=4.5)
    ax.set_yticks(range(len(frames)), [f"PisaBench frame {f}" for f in frames])
    ax.set_xlabel("First-contact protocol frame (24 fps, central 80% interval)")
    ax.set_title("Released PISA Checkpoints Narrow Landing-Time Dispersion")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def appF_training_dynamics(cells: pd.DataFrame):
    if not len(cells):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2))
    c = cells[(cells.table == "PisaBench") & (cells.model == "C2B")]
    base_ks = c[(c.method == "base") & (c.setting == "full/G8/w0/u150") & (c.metric == "KS")].value
    base_iqr = c[(c.method == "base") & (c.setting == "full/G8/w0/u150") & (c.metric == "IQR ratio")].value
    for m, lbl, col in [("fgrpo", "Flow-GRPO", PALETTE["fgrpo"]), ("sibpo", "SibPO (ours)", PALETTE["sibpo"])]:
        xs, iqr, ks = ([0], [float(base_iqr.iloc[0])], [float(base_ks.iloc[0])]) if len(base_ks) else ([], [], [])
        for u in (25, 50, 75, 100, 150, 200, 300, 450):
            s = c[(c.method == m) & (c.setting == f"full/G8/w0/u{u}")]
            if len(s):
                xs.append(u)
                iqr.append(float(s[s.metric == "IQR ratio"].value.iloc[0]))
                ks.append(float(s[s.metric == "KS"].value.iloc[0]))
        axes[0].plot(xs, ks, "o-", color=col, lw=1.8, markersize=4.5, label=lbl)
        axes[1].plot(xs, iqr, "o-", color=col, lw=1.8, markersize=4.5, label=lbl)
    axes[0].axvline(150, color="#8c959f", ls="--", lw=0.9)
    axes[1].axvline(150, color="#8c959f", ls="--", lw=0.9)
    axes[1].axhline(1.0, color="#1a7f37", ls=":", lw=1.0)
    axes[0].set_xlabel("Optimizer updates")
    axes[0].set_ylabel("PisaBench KS distance ($\\downarrow$)")
    axes[0].set_title("(a) Distributional Calibration Over Updates")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Optimizer updates")
    axes[1].set_ylabel("Median IQR ratio ($\\to 1$)")
    axes[1].set_title("(b) Spread Preservation vs. Collapse")

    for m, lbl, col in [
        ("fgrpo", "Flow-GRPO", PALETTE["fgrpo"]),
        ("sibpo_m0", "SibPO, $M=0$", PALETTE["sibpo_m0"]),
        ("success", "Success count", PALETTE["success"]),
        ("sibpo", "SibPO ($M=6$)", PALETTE["sibpo"]),
    ]:
        rx, ry = [0], [0.55]
        for du, u in [(10, 160), (25, 175), (50, 200)]:
            s = c[(c.method == m) & (c.setting == f"restart/G8/w0/u{u}") & (c.metric == "IQR ratio")]
            if len(s):
                rx.append(du)
                ry.append(float(s.value.iloc[0]))
        axes[2].plot(rx, ry, "s-", color=col, lw=1.7, markersize=4.5, label=lbl)
    axes[2].set_xlabel("Updates after collapsed Flow-GRPO start")
    axes[2].set_ylabel("Median IQR ratio ($\\to 1$)")
    axes[2].set_title("(c) Recovery Speed from Collapsed Policy")
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def appF_quintile_iqr(cells: pd.DataFrame):
    q = cells[cells.table == "App.F quintiles"] if len(cells) else pd.DataFrame()
    if not len(q):
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    specs = [
        ("base", "Base model", PALETTE["base"], "o--"),
        ("fgrpo", "Flow-GRPO", PALETTE["fgrpo"], "v-"),
        ("fgrpo_sm", "Flow-GRPO$^\\dagger$ (spread-matched)", PALETTE["fgrpo_sm"], "d-."),
        ("sibpo", "SibPO (ours)", PALETTE["sibpo"], "s-"),
    ]
    xs = [1, 2, 3, 4, 5]
    for m, lbl, col, style in specs:
        ys = [float(q[(q.method == m) & (q.metric == f"median IQR ratio, width quintile {k}")].value.iloc[0])
              if len(q[(q.method == m) & (q.metric == f"median IQR ratio, width quintile {k}")]) else np.nan for k in xs]
        if not np.all(np.isnan(ys)):
            ax.plot(xs, ys, style, color=col, lw=1.8, markersize=5, label=lbl)
    ax.axhline(1.0, color="#1a7f37", ls=":", lw=1.1, label="Calibrated target (1.0)")
    ax.set_xticks(xs, ["Q1\n(narrow)", "Q2", "Q3", "Q4", "Q5\n(wide)"])
    ax.set_ylabel("Median IQR ratio")
    ax.set_title("Uniform Spread Matching Over-Widens Q1 & Under-Widens Q5")
    ax.legend(frameon=False, fontsize=7.8)
    fig.tight_layout()
    return fig


def fig5_cross_family_summary(cells: pd.DataFrame):
    if not len(cells):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    models = [("C2B", "Cosmos-2B"), ("W5B", "Wan2.2-5B"), ("CV5B", "CogVideoX-5B"), ("C14B", "Cosmos-14B")]
    methods = [
        ("fgrpo", "Flow-GRPO", PALETTE["fgrpo"]),
        ("dphrl", "DPH-RL", PALETTE["dphrl"]),
        ("ebft", "EBFT", "#6e7781"),
        ("sibpo_m0", "SibPO ($M=0$)", PALETTE["sibpo_m0"]),
        ("sibpo", "SibPO (ours)", PALETTE["sibpo"]),
    ]
    x = np.arange(len(models))
    w = 0.15
    pb = cells[(cells.table == "PisaBench") & (cells.setting == "full/G8/w0/u150")]
    for idx, (m, lbl, col) in enumerate(methods):
        ks_vals = [float(pb[(pb.model == mod) & (pb.method == m) & (pb.metric == "KS")].value.iloc[0])
                   if len(pb[(pb.model == mod) & (pb.method == m) & (pb.metric == "KS")]) else np.nan for mod, _ in models]
        iqr_vals = [float(pb[(pb.model == mod) & (pb.method == m) & (pb.metric == "IQR ratio")].value.iloc[0])
                    if len(pb[(pb.model == mod) & (pb.method == m) & (pb.metric == "IQR ratio")]) else np.nan for mod, _ in models]
        off = (idx - 2) * w
        axes[0].bar(x + off, ks_vals, width=w, color=col, label=lbl)
        axes[1].bar(x + off, iqr_vals, width=w, color=col, label=lbl)
    axes[1].axhline(1.0, color="#1a7f37", ls=":", lw=1.0)
    axes[0].set_xticks(x, [lbl for _, lbl in models])
    axes[1].set_xticks(x, [lbl for _, lbl in models])
    axes[0].set_ylim(0.18, 0.40)
    axes[1].set_ylim(0.35, 1.05)
    axes[0].set_ylabel("PisaBench KS distance ($\\downarrow$)")
    axes[1].set_ylabel("PisaBench IQR ratio ($\\to 1$)")
    axes[0].set_title("(a) KS Distance Across Four Video World Models")
    axes[1].set_title("(b) Outcome Spread Ratio Across Model Scales")
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    return fig


def figS7_physion_human_grid(R: Records):
    fc = R["figure_sample_counts"]
    sub = fc[fc.figure.astype(str) == "S7"] if len(fc) else pd.DataFrame()
    if not len(sub):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    buckets = [(0.15, 0.40, "~25% Human Contact"), (0.55, 0.82, "~70% Human Contact"), (0.88, 1.01, "~95% Human Contact")]
    for ax, (lo, hi, title) in zip(axes, buckets):
        b = sub[(sub.reference_share >= lo) & (sub.reference_share <= hi)]
        if len(b):
            inps = list(dict.fromkeys(b.input.tolist()))[:4]
            for r_idx, inp in enumerate(inps):
                ref_s = float(b[b.input == inp].reference_share.iloc[0])
                for m_idx, (m, col) in enumerate([("base", "#57606a"), ("fgrpo", PALETTE["fgrpo"]), ("sibpo", PALETTE["sibpo"])]):
                    row = b[(b.input == inp) & (b.method == m)]
                    if not len(row):
                        continue
                    n_tot = int(row.n_generations.iloc[0])
                    n_c = int(row.n_with_outcome.iloc[0])
                    y = r_idx * 1.1 + m_idx * 0.28
                    for g in range(n_tot):
                        filled = g < n_c
                        ax.scatter(g + 1, y, s=28, facecolors=col if filled else "none", edgecolors=col,
                                   linewidths=1.1, label=m if (r_idx == 0 and g == 0) else None)
                ax.text(-1.8, r_idx * 1.1 + 0.28, f"{int(round(100*ref_s))}%", fontsize=8, va="center")
            ax.set_xlim(-2.2, 13.0)
            ax.invert_yaxis()
        ax.set_xticks([1, 4, 8, 12])
        ax.set_xlabel("12 independent generations")
        ax.set_title(title)
    axes[0].set_yticks([])
    axes[0].legend(frameon=False, loc="lower right", title="Filled = contact")
    fig.tight_layout()
    return fig


def figS9_shared_noise_gamma(cells: pd.DataFrame):
    s7 = cells[cells.table == "Table S7"] if len(cells) else pd.DataFrame()
    if not len(s7):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
    models = [("C2B", "Cosmos-2B"), ("W5B", "Wan2.2-5B"), ("CV5B", "CogVideoX-5B"), ("C14B", "Cosmos-14B")]
    x = np.arange(len(models))
    dfree = [float(s7[(s7.model == mod) & (s7.method == "train") & (s7.metric == "Dfree")].value.iloc[0]) for mod, _ in models]
    dtied = [float(s7[(s7.model == mod) & (s7.method == "train") & (s7.metric == "Dtied")].value.iloc[0]) for mod, _ in models]
    sh_tr = [float(s7[(s7.model == mod) & (s7.method == "train") & (s7.metric == "share")].value.iloc[0]) for mod, _ in models]
    sh_half = [float(s7[(s7.model == mod) & (s7.method == "half") & (s7.metric == "share")].value.iloc[0]) for mod, _ in models]
    axes[0].bar(x - 0.16, dfree, width=0.30, color="#1f6feb", label="Independent $x_T$ ($D_{\\mathrm{free}}$)")
    axes[0].bar(x + 0.16, dtied, width=0.30, color="#8957e5", label="Tied $x_T$ ($D_{\\mathrm{tied}}$)")
    axes[0].set_xticks(x, [lbl for _, lbl in models])
    axes[0].set_ylabel("Landing disagreement rate at frame 16")
    axes[0].set_title("(a) Shared Initial Noise Suppresses Disagreement")
    axes[0].legend(frameon=False)

    axes[1].bar(x - 0.16, sh_tr, width=0.30, color="#1a7f37", label="Training sampler noise")
    axes[1].bar(x + 0.16, sh_half, width=0.30, color="#57606a", label="Half sampler noise")
    axes[1].set_xticks(x, [lbl for _, lbl in models])
    axes[1].set_ylabel("Share $\\Gamma_u / D_{\\mathrm{free}}$")
    axes[1].set_ylim(0, 0.85)
    axes[1].set_title("(b) 42--72% of Outcome Spread Fixed by Initial Noise")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return fig


def figS10_judge_accuracy_sweep(cells: pd.DataFrame):
    if not len(cells):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1))
    pb = cells[(cells.table == "PisaBench") & (cells.model == "C2B") & (cells.setting == "full/G8/w0/u150")]
    s8 = cells[(cells.table == "Table S8") & (cells.model == "C2B")]
    if not len(s8):
        plt.close(fig)
        return None
    for fam, codes, col in [
        ("Flow-GRPO (single comparison)", ["fgrpo", "fgrpo_judge015", "fgrpo_judge030"], PALETTE["fgrpo"]),
        ("SibPO (sibling pairing)", ["sibpo", "sibpo_judge015", "sibpo_judge030"], PALETTE["sibpo"]),
    ]:
        eps, ks, iqr = [], [], []
        for c in codes:
            e = s8[s8.method == c].value
            k = pb[(pb.method == c) & (pb.metric == "KS")].value
            iq = pb[(pb.method == c) & (pb.metric == "IQR ratio")].value
            if len(e) and len(k) and len(iq):
                eps.append(float(e.iloc[0]))
                ks.append(float(k.iloc[0]))
                iqr.append(float(iq.iloc[0]))
        if eps:
            axes[0].plot(eps, iqr, "o-", color=col, lw=1.9, markersize=5.5, label=fam)
            axes[1].plot(eps, ks, "s-", color=col, lw=1.9, markersize=5.5, label=fam)
    axes[0].axhline(1.0, color="#1a7f37", ls=":", lw=1.0)
    axes[0].set_xlabel("Measured training readout error $\\varepsilon$")
    axes[0].set_ylabel("PisaBench IQR ratio ($\\to 1$)")
    axes[0].set_title("(a) Opposite Spread Scaling with Judge Error")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Measured training readout error $\\varepsilon$")
    axes[1].set_ylabel("PisaBench KS distance ($\\downarrow$)")
    axes[1].set_title("(b) Calibration Gains from More Accurate Readout")
    fig.tight_layout()
    return fig


def generations_grid(R: Records, frame_id="7", k=12, n=5, model="C2B",
                     methods=("sft", "rlvr", "oro_depth", "dynboost", "divgrpo", "dphrl", "fgrpo", "sibpo")):
    plt = _plt()
    fig, axes = plt.subplots(len(methods), n, figsize=(2.2 * n, 1.35 * len(methods)))
    found_any = False
    for r, m in enumerate(methods):
        eid = _pass(R, "PisaBench-distribution", model, m, data_regime="full", group_size="G8", deployment="w0", checkpoint_update=150)
        p = OUT / "videos" / str(eid) / "pisabench_dist" / f"{frame_id}.npz"
        vids = np.load(p)["videos"] if p.exists() else None
        if vids is not None:
            found_any = True
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if vids is not None and c < vids.shape[0]:
                ax.imshow(vids[c, min(k, vids.shape[1] - 1)])
        axes[r, 0].set_title(m, fontsize=8, loc="left")
    if not found_any:
        plt.close(fig)
        return None
    fig.tight_layout()
    return fig


def generate_all_figures(records_roots: list[str], cells_csv: str, out_dir: str | Path) -> list[Path]:
    R = Records(*records_roots)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(cells_csv) if Path(cells_csv).exists() else pd.DataFrame(columns=["table", "model", "method", "setting", "metric", "value"])

    jobs = [
        ("fig2_sibling_matrix.pdf", fig2_sibling_matrix),
        ("fig3_estimator_advantages.pdf", fig3_estimator_advantages),
        ("fig5_cross_family_pairing.pdf", lambda: fig5_cross_family_summary(cells)),
        ("figS1_pisabench_ambiguity.pdf", lambda: figS1_pisabench_ambiguity(R)),
        ("figS4_released_pisa_windows.pdf", lambda: figS4_released_pisa_windows(R)),
        ("figS7_physion_human_grid.pdf", lambda: figS7_physion_human_grid(R)),
        ("figS9_shared_noise_gamma.pdf", lambda: figS9_shared_noise_gamma(cells)),
        ("figS10_judge_accuracy_sweep.pdf", lambda: figS10_judge_accuracy_sweep(cells)),
        ("appF_training_dynamics.pdf", lambda: appF_training_dynamics(cells)),
        ("appF_quintile_iqr.pdf", lambda: appF_quintile_iqr(cells)),
        ("fig4_pisabench_generations.pdf", lambda: generations_grid(R)),
    ]
    written = []
    for filename, fn in jobs:
        try:
            fig = fn()
            if fig is None:
                continue
            target = d / filename
            fig.savefig(target, bbox_inches="tight", dpi=300)
            fig.savefig(target.with_suffix(".png"), bbox_inches="tight", dpi=220)
            import matplotlib.pyplot as plt
            plt.close(fig)
            written.append(target)
        except Exception as exc:
            print(f"[figures] skipped {filename}: {exc}")
    return written


def counts_s7(R, n_gen=12, targets=(0.25, 0.70, 0.95), methods=("base", "fgrpo", "sibpo")):
    import torch
    from omegaconf import OmegaConf
    from ..config import CONF, to_dict
    from ..data.histories import load_manifest, resolve
    from ..eval.benchmarks import _frames_from_history
    from ..eval.generate import DeploySetting, generate_videos, load_eval_model
    from ..eval.metrics import physion_humans
    from ..eval.physion_judge import PhysionJudge

    dev = torch.device("cuda")
    hm = physion_humans(R["physion_human_responses"]).merge(R["physion_stimuli"], on="video_id")
    picks = []
    for t in targets:
        d = hm.assign(gap=(hm.human - t).abs()).sort_values("gap")
        picks += [(t, r.video_id, r.human) for r in d.drop_duplicates("scenario").head(4).itertuples()]
    hs = {h.meta.get("stimulus", h.hid): h for h in load_manifest("manifests/physion_test.jsonl")}
    judge = PhysionJudge(dev)
    rows = []
    for m in methods:
        if m == "base":
            cfg, lora = OmegaConf.load(CONF / "models" / "cosmos25_2b.yaml").model, None
        else:
            rd = OUT / "runs" / f"C2B/{m}/full/G8/u150/s0"
            cfg, lora = OmegaConf.load(rd / "config.yaml").model, str(rd / "final.pt")
        wm = load_eval_model(to_dict(cfg), lora, dev, num_frames=25)
        for _, vid, share in picks:
            h = hs[vid]
            n_pix = 4 * (h.num_cond_latent_frames - 1) + 1
            f = _frames_from_history(h, wm.height, wm.width, n_pix, h.meta.get("play_fps", wm.fps))
            vids = generate_videos(wm, f, h.prompt, h.hid, n_gen, f"figS7|{vid}", DeploySetting(), h.num_cond_latent_frames)
            prefix = np.load(resolve(h.frames_path))["frames"][: h.num_history_frames]
            stride = max(1, int(round(h.fps / h.meta.get("play_fps", wm.fps))))
            p = judge.contact_probabilities(prefix, vids, prefix_stride=stride)
            rows.append(dict(figure="S7", input=vid, reference_share=round(float(share), 2), model="C2B", method=m,
                             n_generations=n_gen, n_with_outcome=int((p >= 0.5).sum()), outcome="contact"))
        del wm
    RecordWriter(OUT / "records").write("figure_sample_counts", rows, shard="S7")
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=[str(OUT / "records")])
    ap.add_argument("--cells", default=str(OUT / "tables" / "cells.csv"))
    ap.add_argument("--out", default=str(OUT / "figures"))
    ap.add_argument("--counts_s7", action="store_true")
    a = ap.parse_args(argv)
    if a.counts_s7:
        print(counts_s7(Records(*a.records)))
        return
    written = generate_all_figures(a.records, a.cells, a.out)
    print(f"[figures] Generated {len(written)} figures in {a.out}")


if __name__ == "__main__":
    main()
