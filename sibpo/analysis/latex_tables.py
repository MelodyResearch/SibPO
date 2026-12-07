"""Publication-grade LaTeX table exporter (Table1.tex, Table2.tex, TableS1.tex..TableS9.tex)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

METHOD_LABELS = {
    "base": "Base model",
    "base_sm": "Base model$^\\dagger$ (spread-matched)",
    "sft": "SFT (matched compute)",
    "rlvr": "RLVR-World (L1 + LPIPS)",
    "rlvr_released": "RLVR-World (released)",
    "rlvr_retrained": "RLVR-World (retrained)",
    "fgrpo": "Flow-GRPO",
    "fgrpo_sm": "Flow-GRPO$^\\dagger$ (spread-matched)",
    "oro_seg": "PISA-ORO (Seg)",
    "oro_flow": "PISA-ORO (Flow)",
    "oro_depth": "PISA-ORO (Depth)",
    "dynboost": "DynamicsBoost",
    "divgrpo": "DiverseGRPO",
    "dphrl": "DPH-RL",
    "ebft": "EBFT",
    "success": "Success count ($\\lambda=0$)",
    "single_cmp": "Single comparison",
    "sibpo_m0": "SibPO ($M=0$, quadratic)",
    "sibpo_lam05": "SibPO ($\\lambda=0.5$)",
    "sibpo_lam15": "SibPO ($\\lambda=1.5$)",
    "sibpo_gmean": "SibPO (group-mean baseline)",
    "sibpo_l1lpips": "SibPO (L1 + LPIPS kernel)",
    "sibpo": "\\textbf{SibPO (ours)}",
    "sibpo_shared_xT": "SibPO (shared initial noise $x_T$)",
    "sibpo_other_h": "SibPO (other-history partner)",
    "sibpo_mean_others": "SibPO (mean-of-others baseline)",
    "sibpo_group_std": "SibPO (group-std scaling)",
    "fgrpo_judge015": "Flow-GRPO ($\\eta=0.15$)",
    "fgrpo_judge030": "Flow-GRPO ($\\eta=0.30$)",
    "sibpo_judge015": "SibPO ($\\eta=0.15$)",
    "sibpo_judge030": "SibPO ($\\eta=0.30$)",
}


def _lookup(cells: pd.DataFrame, table: str, model: str, method: str, metric: str, setting: str | None = None, fmt: str = ".3f") -> str:
    sub = cells[(cells.table == table) & (cells.model == model) & (cells.method == method) & (cells.metric == metric)]
    if setting is not None:
        sub = sub[sub.setting.fillna("") == setting]
    if not len(sub) or pd.isna(sub.value.iloc[0]):
        return "--"
    return format(float(sub.value.iloc[0]), fmt)


def _write_tex(path: Path, caption: str, label: str, col_spec: str, header_row: str, body_rows: list[str]):
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        header_row + " \\\\",
        "\\midrule",
        *[r + " \\\\" for r in body_rows],
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def export_all_latex_tables(cells: pd.DataFrame, train_reg: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if not len(cells):
        return written

    main_methods = [
        "base", "base_sm", "sft", "rlvr", "oro_seg", "oro_flow", "oro_depth",
        "dynboost", "divgrpo", "dphrl", "ebft", "fgrpo", "fgrpo_sm",
        "single_cmp", "success", "sibpo_m0", "sibpo",
    ]

    # Table 1: Cosmos-Predict2.5-2B primary distributional benchmarks
    t1_rows = []
    for m in main_methods:
        dep_pb = "full/G8/w0/u150"
        dep_ph = "G8/w0"
        row = [
            METHOD_LABELS.get(m, m),
            _lookup(cells, "PisaBench", "C2B", m, "KS", dep_pb, ".3f"),
            _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", dep_pb, ".2f"),
            _lookup(cells, "Physion", "C2B", m, "accuracy %", dep_ph, ".1f"),
            _lookup(cells, "Physion", "C2B", m, "Pearson with humans", dep_ph, ".3f"),
            _lookup(cells, "Physion", "C2B", m, "Cohen kappa", dep_ph, ".3f"),
            _lookup(cells, "Physion", "C2B", m, "fair Brier", dep_ph, ".3f"),
            _lookup(cells, "Kubric (ours)", "C2B", m, "KS", None, ".3f"),
        ]
        if any(x != "--" for x in row[1:]):
            t1_rows.append(" & ".join(row))
    p = out / "Table1.tex"
    _write_tex(
        p,
        "Distributional physical calibration on Cosmos-Predict2.5-2B ($G=8$, 150 updates, 3 seeds).",
        "tab:main_c2b",
        "lccccccc",
        "Method & Pisa KS $\\downarrow$ & Pisa IQR $\\to 1$ & Phys Acc $\\uparrow$ & Phys $r$ $\\uparrow$ & Phys $\\kappa$ $\\uparrow$ & Fair Brier $\\downarrow$ & Kubric KS $\\downarrow$",
        t1_rows,
    )
    written.append(p)

    # Table 2: Cross-backbone generality & out-of-domain transfer (PAWBench & CaliBench)
    t2_rows = []
    for mod, mlbl in [("C2B", "Cosmos-2B"), ("W5B", "Wan2.2-5B"), ("CV5B", "CogVideoX-5B"), ("C14B", "Cosmos-14B")]:
        for m in ["base", "sft", "fgrpo", "divgrpo", "dphrl", "ebft", "sibpo_m0", "sibpo"]:
            row = [
                f"{mlbl} -- {METHOD_LABELS.get(m, m)}",
                _lookup(cells, "PisaBench", mod, m, "KS", "full/G8/w0/u150", ".3f"),
                _lookup(cells, "PisaBench", mod, m, "IQR ratio", "full/G8/w0/u150", ".2f"),
                _lookup(cells, "Physion", mod, m, "fair Brier", "G8/w0", ".3f"),
                _lookup(cells, "Kubric (ours)", mod, m, "KS", None, ".3f"),
                _lookup(cells, "PAWBench", mod, m, "TVD x100", None, ".1f"),
                _lookup(cells, "CaliBench", mod, m, "mnTV", None, ".3f"),
            ]
            if any(x != "--" for x in row[1:]):
                t2_rows.append(" & ".join(row))
    p = out / "Table2.tex"
    _write_tex(
        p,
        "Cross-family post-training and zero-shot calibration transfer to PAWBench and CaliBench.",
        "tab:generality_transfer",
        "lcccccc",
        "Backbone / Method & Pisa KS $\\downarrow$ & Pisa IQR & Phys Brier $\\downarrow$ & Kubric KS $\\downarrow$ & PAW TVD $\\downarrow$ & Cali mnTV $\\downarrow$",
        t2_rows,
    )
    written.append(p)

    # Table S1: Compute budget & GPU-hour summary (16x A100-80GB)
    s1_rows = []
    if len(train_reg) and "gpu_hours" in train_reg.columns:
        g_tr = train_reg.dropna(subset=["gpu_hours"]).groupby(["model", "method"], as_index=False).agg(
            n_runs=("run_id", "count"), mean_h=("gpu_hours", "mean"), tot_h=("gpu_hours", "sum")
        )
        for r in g_tr.head(24).itertuples():
            s1_rows.append(f"{r.model} & {METHOD_LABELS.get(r.method, r.method)} & {int(r.n_runs)} & {r.mean_h:.2f} & {r.tot_h:.1f}")
    if not s1_rows:
        s1_rows.append("-- & -- & -- & -- & --")
    p = out / "TableS1.tex"
    _write_tex(p, "Training compute summary on 16 $\\times$ NVIDIA A100-SXM4-80GB.", "tab:s1_compute", "llccc",
               "Model & Method & Runs & Mean GPU-h / run & Total GPU-h", s1_rows)
    written.append(p)

    # Table S2: Single-video perceptual & motion metrics
    s2_rows = []
    for mod in ("C2B", "W5B", "CV5B", "C14B"):
        for m in ("base", "sft", "fgrpo", "dphrl", "sibpo"):
            r = [
                f"{mod} -- {METHOD_LABELS.get(m, m)}",
                _lookup(cells, "Single-video", mod, m, "PisaBench L2 x1e-2", None, ".2f"),
                _lookup(cells, "Single-video", mod, m, "PisaBench IoU x1e-2", None, ".1f"),
                _lookup(cells, "Single-video", mod, m, "Physics-IQ score", None, ".1f"),
                _lookup(cells, "Single-video", mod, m, "VBench-I2V dynamic degree", None, ".1f"),
            ]
            if any(x != "--" for x in r[1:]):
                s2_rows.append(" & ".join(r))
    p = out / "TableS2.tex"
    _write_tex(p, "Single-video trajectory accuracy, Physics-IQ, and VBench-I2V dynamic degree.", "tab:s2_single_video",
               "lcccc", "Model / Method & Pisa L2 ($\\times 10^{-2}$) $\\downarrow$ & Pisa IoU ($\\times 10^{-2}$) $\\uparrow$ & Physics-IQ $\\uparrow$ & VBench Dyn $\\uparrow$", s2_rows or ["-- & -- & -- & -- & --"])
    written.append(p)

    # Table S3: Autoregressive iVideoGPT on RT-1 & SIMPLER Real2Sim
    s3_rows = []
    for m in ("base", "sft", "rlvr_released", "rlvr_retrained", "dynboost", "divgrpo", "dphrl", "sibpo_l1lpips", "sibpo"):
        r = [
            METHOD_LABELS.get(m, m),
            _lookup(cells, "Table S3", "IVG", m, "MSE x1e-2", None, ".2f"),
            _lookup(cells, "Table S3", "IVG", m, "LPIPS x1e-2", None, ".2f"),
            _lookup(cells, "Table S3", "IVG", m, "Disp x1e-2", None, ".2f"),
            _lookup(cells, "Table S3", "IVG", m, "Real2Sim MAE x1e-2", None, ".1f"),
            _lookup(cells, "Table S3", "IVG", m, "Real2Sim rho", None, ".2f"),
            _lookup(cells, "Table S3", "IVG", m, "Real2Sim Brier", None, ".3f"),
        ]
        if any(x != "--" for x in r[1:]):
            s3_rows.append(" & ".join(r))
    p = out / "TableS3.tex"
    _write_tex(p, "Autoregressive iVideoGPT post-training on Open X-Embodiment RT-1 and SIMPLER Real2Sim.", "tab:s3_ivideogpt",
               "lcccccc", "Method & MSE $\\downarrow$ & LPIPS $\\downarrow$ & Disp $\\uparrow$ & R2S MAE $\\downarrow$ & R2S $\\rho$ $\\uparrow$ & R2S Brier $\\downarrow$", s3_rows or ["-- & -- & -- & -- & -- & -- & --"])
    written.append(p)

    # Table S4: Group size sweep (G = 4, 8, 16)
    s4_rows = []
    for G in ("G4", "G8", "G16"):
        for m in ("fgrpo", "success", "sibpo_m0", "sibpo"):
            r = [
                f"{G} -- {METHOD_LABELS.get(m, m)}",
                _lookup(cells, "PisaBench", "C2B", m, "KS", f"full/{G}/w0/u150", ".3f"),
                _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", f"full/{G}/w0/u150", ".2f"),
                _lookup(cells, "Physion", "C2B", m, "fair Brier", f"{G}/w0", ".3f"),
            ]
            if any(x != "--" for x in r[1:]):
                s4_rows.append(" & ".join(r))
    p = out / "TableS4.tex"
    _write_tex(p, "Effect of sibling group size $G \\in \\{4, 8, 16\\}$ on Cosmos-Predict2.5-2B.", "tab:s4_groupsize",
               "lccc", "Group Size / Method & Pisa KS $\\downarrow$ & Pisa IQR $\\to 1$ & Physion Fair Brier $\\downarrow$", s4_rows or ["-- & -- & -- & --"])
    written.append(p)

    # Table S5: Held-out physical regime transfer (no-falling PisaBench & leave-one-scenario-out Physion)
    s5_rows = []
    for m in ("base", "sft", "fgrpo", "dphrl", "sibpo"):
        r = [
            METHOD_LABELS.get(m, m),
            _lookup(cells, "PisaBench", "C2B", m, "KS", "no_falling/G8/w0/u150", ".3f"),
            _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", "no_falling/G8/w0/u150", ".2f"),
            _lookup(cells, "Physion held-out (all-but-one)", "C2B", m, "fair Brier", None, ".3f"),
        ]
        if any(x != "--" for x in r[1:]):
            s5_rows.append(" & ".join(r))
    p = out / "TableS5.tex"
    _write_tex(p, "Out-of-regime physical generalisation (held-out falling training & held-out Physion scenarios).", "tab:s5_heldout",
               "lccc", "Method & Held-out Pisa KS $\\downarrow$ & Held-out Pisa IQR & Held-out Physion Brier $\\downarrow$", s5_rows or ["-- & -- & -- & --"])
    written.append(p)

    # Table S6: Pairing & estimator ablations (Proposition 2 empirical verification)
    s6_rows = []
    for m in ("sibpo", "sibpo_m0", "sibpo_lam05", "sibpo_lam15", "success", "sibpo_gmean", "sibpo_mean_others", "sibpo_group_std", "sibpo_shared_xT", "sibpo_other_h"):
        r = [
            METHOD_LABELS.get(m, m),
            _lookup(cells, "PisaBench", "C2B", m, "KS", "full/G8/w0/u150", ".3f"),
            _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", "full/G8/w0/u150", ".2f"),
            _lookup(cells, "PisaBench", "C2B", m, "dispersion ratio S", "full/G8/w0/u150", ".2f"),
            _lookup(cells, "Physion", "C2B", m, "fair Brier", "G8/w0", ".3f"),
        ]
        if any(x != "--" for x in r[1:]):
            s6_rows.append(" & ".join(r))
    p = out / "TableS6.tex"
    _write_tex(p, "Ablation of sibling polynomial order, subtraction weight, baseline, scaling, and independent noise.", "tab:s6_ablations",
               "lcccc", "Variant & Pisa KS $\\downarrow$ & Pisa IQR $\\to 1$ & Dispersion $S$ $\\to 1$ & Physion Brier $\\downarrow$", s6_rows or ["-- & -- & -- & -- & --"])
    written.append(p)

    # Table S7: Shared vs. independent initial noise outcome variance share Gamma_u
    s7_rows = []
    for mod in ("C2B", "W5B", "CV5B", "C14B"):
        for nz in ("train", "half"):
            r = [
                f"{mod} ({nz})",
                _lookup(cells, "Table S7", mod, nz, "Dfree", None, ".3f"),
                _lookup(cells, "Table S7", mod, nz, "Dtied", None, ".3f"),
                _lookup(cells, "Table S7", mod, nz, "Gamma_u", None, ".3f"),
                _lookup(cells, "Table S7", mod, nz, "share", None, ".2f"),
            ]
            if any(x != "--" for x in r[1:]):
                s7_rows.append(" & ".join(r))
    p = out / "TableS7.tex"
    _write_tex(p, "Outcome disagreement decomposition between initial noise $x_T$ and step noise.", "tab:s7_gamma_u",
               "lcccc", "Model (Sampler Noise) & $D_{\\mathrm{free}}$ & $D_{\\mathrm{tied}}$ & $\\Gamma_u$ & Share $\\Gamma_u / D_{\\mathrm{free}}$", s7_rows or ["-- & -- & -- & -- & --"])
    written.append(p)

    # Table S8: Readout judge flip sensitivity (Corollary S1)
    s8_rows = []
    for m in ("fgrpo", "fgrpo_judge015", "fgrpo_judge030", "sibpo", "sibpo_judge015", "sibpo_judge030"):
        r = [
            METHOD_LABELS.get(m, m),
            _lookup(cells, "Table S8", "C2B", m, "readout error eps", None, ".3f"),
            _lookup(cells, "PisaBench", "C2B", m, "KS", "full/G8/w0/u150", ".3f"),
            _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", "full/G8/w0/u150", ".2f"),
            _lookup(cells, "PisaBench", "C2B", m, "dispersion ratio S", "full/G8/w0/u150", ".2f"),
        ]
        if any(x != "--" for x in r[1:]):
            s8_rows.append(" & ".join(r))
    p = out / "TableS8.tex"
    _write_tex(p, "Opposite dispersion scaling under controlled readout flip noise (Corollary S1).", "tab:s8_judge_noise",
               "lcccc", "Method & Measured $\\varepsilon$ & Pisa KS $\\downarrow$ & Pisa IQR $\\to 1$ & Dispersion $S$", s8_rows or ["-- & -- & -- & -- & --"])
    written.append(p)

    # Table S9: Guidance & spread-matched deployment sensitivity
    s9_rows = []
    for dep in ("w0", "half_cfg", "no_cfg"):
        for m in ("base", "fgrpo", "sibpo"):
            r = [
                f"{dep} -- {METHOD_LABELS.get(m, m)}",
                _lookup(cells, "PisaBench", "C2B", m, "KS", f"full/G8/{dep}/u150", ".3f"),
                _lookup(cells, "PisaBench", "C2B", m, "IQR ratio", f"full/G8/{dep}/u150", ".2f"),
                _lookup(cells, "PisaBench", "C2B", m, "dispersion ratio S", f"full/G8/{dep}/u150", ".2f"),
            ]
            if any(x != "--" for x in r[1:]):
                s9_rows.append(" & ".join(r))
    p = out / "TableS9.tex"
    _write_tex(p, "Classifier-free guidance and sampler dispersion sensitivity on Cosmos-Predict2.5-2B.", "tab:s9_guidance",
               "lccc", "Deployment / Method & Pisa KS $\\downarrow$ & Pisa IQR $\\to 1$ & Dispersion $S$", s9_rows or ["-- & -- & -- & --"])
    written.append(p)

    return written
