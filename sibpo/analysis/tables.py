"""Compute all experimental summary tables, LaTeX tables, bootstrap confidence intervals,
and diagnostic checks directly from evaluation records.

    python -m sibpo.analysis.tables --records $SIBPO_OUT/records --out $SIBPO_OUT/tables

Outputs:
    cells.csv                        unrounded metric values across all benchmarks & settings
    intervals.csv                    two-level paired bootstrap 95% CIs for configs/hypothesis_comparisons.csv
    checks.csv                       diagnostic statistics (width correlations, readability, scene win counts)
    pawbench_scene_readability.csv   per-model PAWBench scene readability filter
    <table>.md                       Markdown tables
    latex/Table1.tex..TableS9.tex    publication-ready LaTeX tables
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval import metrics as Mx
from ..eval.stats import paired_difference_ci
from ..records.io import Records
from .latex_tables import export_all_latex_tables

ROOT = Path(__file__).resolve().parents[2]
HYPOTHESIS_COMPARISONS = ROOT / "configs" / "hypothesis_comparisons.csv"
QUINTILE_METHODS = ("base", "fgrpo", "fgrpo_sm", "sibpo")


def _dep(d: str) -> str:
    return "w0" if str(d).startswith("sm_") else str(d)


class Builder:
    def __init__(self, records: Records, paw_threshold: float = 0.8, paw_scope: str = "model"):
        self.R = records
        ev = records["registry_evaluations"].copy()
        if len(ev):
            ev["checkpoint_update"] = ev["checkpoint_update"].astype(str)
        self.ev = ev
        self.paw_threshold, self.paw_scope = paw_threshold, paw_scope
        self.cells: list[dict] = []
        self.missing: list[dict] = []
        self.unit_values: dict = {}
        self._r2s_pairs: dict = {}

    def passes(self, bench, **kw) -> pd.DataFrame:
        if not len(self.ev):
            return pd.DataFrame()
        e = self.ev[self.ev.benchmark == bench]
        for k, v in kw.items():
            e = e[e[k].astype(str) == str(v)] if v is not None else e[e[k].isna()]
        return e.sort_values("seed")

    def add(self, table, model, method, setting, metric, value, **extra):
        self.cells.append(dict(table=table, model=model, method=method, setting=setting, metric=metric,
                               value=float(value) if value is not None else np.nan, **extra))

    def _have(self, table, ids) -> bool:
        df = self.R[table]
        present = set(df.eval_id.unique()) if len(df) else set()
        miss = [i for i in ids if i not in present]
        if miss:
            self.missing.append(dict(table=table, eval_ids=" ".join(miss[:20]), n_missing=len(miss)))
        return not miss

    @lru_cache(maxsize=None)
    def _pb_index(self):
        g = self.R["pisabench_generations"]
        return {k: v for k, v in g.groupby("eval_id")} if len(g) else {}

    @lru_cache(maxsize=None)
    def pb_frames(self, eval_id) -> pd.DataFrame:
        mc = self.R["pisabench_reference_mc"]
        return Mx.pisabench_frame_stats(self._pb_index()[eval_id], mc)

    def pisabench(self):
        P = self.passes("PisaBench-distribution")
        if not len(P) or not len(self.R["pisabench_generations"]):
            return
        for key, g in P.groupby(["model", "method", "data_regime", "group_size", "deployment", "checkpoint_update"]):
            model, method, regime, G, dep, ck = key
            if not self._have("pisabench_generations", g.eval_id):
                continue
            per = [self.pb_frames(e) for e in g.eval_id]
            c = Mx.pisabench_cell(per)
            setting = f"{regime}/{G}/{_dep(dep)}/u{ck}"
            for metric, k in (("KS", "ks"), ("IQR ratio", "iqr_ratio"), ("dispersion ratio S", "s_ratio")):
                self.add("PisaBench", model, method, setting, metric, c[k])
            self.unit_values[("pb_ks", model, method, setting)] = np.array([p.sort_values("frame_id").ks.to_numpy() for p in per])

    def quintiles(self):
        fr = self.R["pisabench_frames"]
        if not len(fr) or not len(self.R["pisabench_generations"]):
            return
        q = dict(zip(fr.frame_id.astype(str), fr.sim_width_quintile.astype(int)))
        for m in QUINTILE_METHODS:
            g = self.passes("PisaBench-distribution", model="C2B", method=m, data_regime="full", group_size="G8", checkpoint_update="150")
            g = g[g.deployment.isin(["w0", "sm_base", "sm_fgrpo"])]
            if not len(g) or not self._have("pisabench_generations", g.eval_id):
                continue
            per = pd.concat([self.pb_frames(e) for e in g.eval_id]).groupby("frame_id").iqr_ratio.mean()
            for k in range(1, 6):
                vals = [v for f, v in per.items() if q[str(f)] == k]
                self.add("App.F quintiles", "C2B", m, None, f"median IQR ratio, width quintile {k}", np.median(vals))

    @lru_cache(maxsize=None)
    def _ph_index(self):
        c = self.R["physion_continuations"]
        return {k: v for k, v in c.groupby("eval_id")} if len(c) else {}

    @lru_cache(maxsize=None)
    def ph_videos(self, eval_id) -> pd.DataFrame:
        return Mx.physion_video_stats(self._ph_index()[eval_id], self.R["physion_stimuli"])

    def physion(self):
        P = self.passes("Physion-OCP")
        if not len(P) or not len(self.R["physion_continuations"]):
            return
        humans = self.R["physion_human_responses"]
        full = P[P.heldout_scenario.isna()]
        for key, g in full.groupby(["model", "method", "group_size", "deployment"]):
            model, method, G, dep = key
            if not self._have("physion_continuations", g.eval_id):
                continue
            pm = [Mx.physion_pass(self.ph_videos(e), humans) for e in g.eval_id]
            setting = f"{G}/{_dep(dep)}"
            for metric, k in (("accuracy %", "accuracy"), ("Pearson with humans", "pearson"), ("Cohen kappa", "kappa"), ("fair Brier", "fair_brier")):
                self.add("Physion", model, method, setting, metric, np.mean([p[k] for p in pm]))
            self.unit_values[("ph_brier", model, method, setting)] = np.array([self.ph_videos(e).sort_values("video_id").fair_brier.to_numpy() for e in g.eval_id])
        abo = P[P.heldout_scenario.notna()]
        for (model, method), g in abo.groupby(["model", "method"]):
            if not self._have("physion_continuations", g.eval_id):
                continue
            per_seed = [pd.concat([self.ph_videos(e) for e in gs.eval_id]).fair_brier.mean() for _, gs in g.groupby("seed")]
            self.add("Physion held-out (all-but-one)", model, method, None, "fair Brier", np.mean(per_seed))

    def kubric(self):
        P = self.passes("Kubric-distributional")
        gen = self.R["kubric_generations"]
        if not len(P) or not len(gen):
            return
        rr, sc, cells = self.R["kubric_reference_reruns"], self.R["kubric_test_scenes"], self.R["kubric_cells"]
        idx = {k: v for k, v in gen.groupby("eval_id")}
        for (model, method), g in P.groupby(["model", "method"]):
            if not self._have("kubric_generations", g.eval_id):
                continue
            per = [Mx.kubric_pass(idx[e], rr, sc, cells) for e in g.eval_id]
            self.add("Kubric (ours)", model, method, None, "KS", np.mean([Mx.kubric_value(p) for p in per]))
            self.unit_values[("ku_ks", model, method, None)] = np.array([p.sort_values("scene_id").ks.to_numpy() for p in per])

    def paw_cali(self):
        P = self.passes("PAWBench+CaliBench")
        cal, cov, cb = (self.R[t] for t in ("pawbench_calibration_generations", "pawbench_coverage_generations", "calibench_generations"))
        if not len(P) or not len(cal):
            return
        ref = self.R["pawbench_reference"]
        refs = {s: g for s, g in ref.groupby("scene_id")}
        models = P.set_index("eval_id").model
        read = Mx.paw_readability(cal[cal.eval_id.isin(P.eval_id)], models, self.paw_threshold, self.paw_scope)
        self.readability = read
        ok = {(r.model, r.scene_id) for r in read.itertuples() if r.passes_readability}
        cal_i, cov_i = {k: v for k, v in cal.groupby("eval_id")}, {k: v for k, v in cov.groupby("eval_id")}
        cb_i = {k: v for k, v in cb.groupby("eval_id")} if len(cb) else {}
        cref = {s: g for s, g in self.R["calibench_reference"].groupby("scene_id")}
        for (model, method), g in P.groupby(["model", "method"]):
            if not self._have("pawbench_calibration_generations", g.eval_id):
                continue
            tv_units, tvs, covs, mn, mno, mn_units = [], [], [], [], [], []
            for e in g.eval_id:
                sc = {s: Mx.paw_scene_tvd(d.outcome.astype(int), refs[s]) for s, d in cal_i[e].groupby("scene_id") if (model, s) in ok}
                tv_units.append([100 * sc[s] for s in sorted(sc)])
                tvs.append(100 * np.mean(list(sc.values())))
                if e in cov_i:
                    covs.append(np.mean([Mx.paw_coverage(d.outcome.astype(int), refs[s]) for s, d in cov_i[e].groupby("scene_id")]))
                if e in cb_i:
                    r = [Mx.calibench_scene(d.outcome, cref[s]) for s, d in sorted(cb_i[e].groupby("scene_id"))]
                    mn.append(np.mean([x["mntv"] for x in r]))
                    mno.append(np.mean([x["mntv_official"] for x in r]))
                    mn_units.append([x["mntv"] for x in r])
            self.add("PAWBench", model, method, None, "TVD x100", np.mean(tvs))
            self.unit_values[("paw_tvd", model, method, None)] = np.array(tv_units)
            if covs:
                self.add("PAWBench coverage", model, method, None, "coverage of legal outcomes %", np.mean(covs))
            if mn:
                self.add("CaliBench", model, method, None, "mnTV", np.mean(mn), official_value=np.mean(mno))
                self.unit_values[("cali", model, method, None)] = np.array(mn_units)

    def single_video(self):
        sv = self.R["pisabench_realvideo_metrics"]
        if not len(sv):
            return
        piq, vb, var = self.R["physicsiq_generations"], self.R["vbench_i2v_dynamic"], self.R["physicsiq_physical_variance"]
        for bench in ("single-video (PisaBench real, Physics-IQ, VBench-I2V)", "single-video (PisaBench real)"):
            P = self.passes(bench)
            for (model, method), g in P.groupby(["model", "method"]):
                if not self._have("pisabench_realvideo_metrics", g.eval_id):
                    continue
                s = sv[sv.eval_id.isin(g.eval_id)].groupby("eval_id")
                if model == "OSP":
                    self.add("App.E released", model, method, None, "L2 x1e-2", 100 * s.traj_l2.mean().mean())
                    self.add("App.E released", model, method, None, "Chamfer", s.chamfer.mean().mean())
                    self.add("App.E released", model, method, None, "IoU", s.mask_iou.mean().mean())
                    continue
                self.add("Single-video", model, method, None, "PisaBench L2 x1e-2", 100 * s.traj_l2.mean().mean())
                self.add("Single-video", model, method, None, "PisaBench IoU x1e-2", 100 * s.mask_iou.mean().mean())
                if len(piq):
                    sc = [Mx.physics_iq_score(piq[piq.eval_id == e], var) for e in g.eval_id]
                    self.add("Single-video", model, method, None, "Physics-IQ score", np.mean(sc))
                if len(vb):
                    d = vb[vb.eval_id.isin(g.eval_id)].groupby("eval_id").dynamic.mean().mean()
                    self.add("Single-video", model, method, None, "VBench-I2V dynamic degree", 100 * d)

    def ivideogpt(self):
        P = self.passes("iVideoGPT RT-1 + Real2Sim")
        gen = self.R["rt1_generations"]
        if not len(P) or not len(gen):
            return
        disp, rol, real = self.R["rt1_history_dispersion"], self.R["real2sim_rollouts"], self.R["simpler_real_success_rates"]
        gi = {k: v for k, v in gen.groupby("eval_id")}
        for (model, method), g in P.groupby(["model", "method"]):
            if not self._have("rt1_generations", g.eval_id):
                continue
            ids = list(g.eval_id)
            self.add("Table S3", model, method, None, "MSE x1e-2", np.mean([gi[e].mse_x1e2.mean() for e in ids]))
            self.add("Table S3", model, method, None, "LPIPS x1e-2", np.mean([gi[e].lpips_x1e2.mean() for e in ids]))
            d = disp[disp.eval_id.isin(ids)]
            if len(d):
                self.add("Table S3", model, method, None, "Disp x1e-2", d.groupby("eval_id").dispersion_l1_x1e2_first32.mean().mean())
            r = [Mx.real2sim(rol[rol.eval_id == e], real) for e in ids if (rol.eval_id == e).any()]
            if r:
                self.add("Table S3", model, method, None, "Real2Sim MAE x1e-2", np.mean([x["mae"] for x in r]))
                self.add("Table S3", model, method, None, "Real2Sim rho", np.mean([x["rho"] for x in r]),
                         pooled_pearson=np.mean([x["rho_pooled_pearson"] for x in r]))
                self.add("Table S3", model, method, None, "Real2Sim Brier", np.mean([x["brier"] for x in r]))
                self.unit_values[("r2s", model, method, None)] = np.array(
                    [100 * np.abs(x["pairs"].sort_values(["policy", "task"]).eval("sim - real_success_rate")).to_numpy() for x in r]
                )
                self._r2s_pairs[method] = pd.concat([x["pairs"] for x in r]).groupby(["policy", "task"], as_index=False).mean(numeric_only=True)
            if method in ("base", "rlvr_released"):
                for n in (1, 100):
                    self.add("App.E best-of-N", model, method, None, f"LPIPS best-of-{n}", np.mean([Mx.best_of_n(gi[e], n) for e in ids]))

    def appendix(self):
        rep = self.R["shared_noise_replays"]
        for (model, noise), g in rep.groupby(["model", "sampler_noise"]) if len(rep) else []:
            r = Mx.gamma_u(g)
            for metric, k in (("Dfree", "D_free"), ("Dtied", "D_tied"), ("Gamma_u", "gamma_u"), ("share", "share")):
                self.add("Table S7", model, noise, None, metric, r[k])
        ann = self.R["judge_readout_annotations"]
        for method, g in ann.groupby("method") if len(ann) else []:
            self.add("Table S8", "C2B", method, None, "readout error eps", Mx.readout_error_vs_annotators(g))
        rec = self.R["recorded_readout_check"]
        if len(rec):
            self.add("App.H", "-", "recorded videos", None, "readout error", float(np.mean(rec.training_readout != rec.simulator_landing_frame)))
        ag = self.R["readout_judge_agreement"]
        for (method, ck), g in ag.groupby(["method", "checkpoint_update"]) if len(ag) else []:
            r = g[g.official_judge_readable.astype(int) == 1]
            self.add("App.J", "C2B", method, None, f"readout/judge agreement after {ck} updates", float(r.readout_agrees_with_judge.astype(int).mean()))
        logs = self.R["training_logs"]
        if len(logs):
            lg = logs[(logs["update"].astype(int) == 150) & logs.run_id.str.match(r"C2B/[a-z_0-9]+/full/G8/u150/s\d")]
            for method, g in lg.groupby(lg.run_id.str.split("/").str[1]):
                self.add("App.J", "C2B", method, None, "KL to reference after 150 updates", g.kl_to_reference.mean())
        iou = self.R["pisabench_simscene_iou_u25"]
        if len(iou):
            m = iou.merge(self.ev[["eval_id", "method"]], on="eval_id")
            for method, g in m.groupby("method"):
                self.add("App.F", "C2B", method, None, "simulated-scene IoU after 25 updates", g.sim_mask_iou.mean())
        fc = self.R["figure_sample_counts"]
        if len(fc):
            s7 = fc[(fc.figure.astype(str) == "S7") & fc.reference_share.between(0.1, 0.9)]
            for method, g in s7.groupby("method"):
                d = np.abs(g.n_with_outcome / g.n_generations - g.reference_share).mean()
                self.add("App.F Figure S7", "C2B", method, None, "mean |generated - human contact share|, 8 ambiguous frames", d)

    def intervals(self) -> pd.DataFrame:
        if not HYPOTHESIS_COMPARISONS.exists():
            return pd.DataFrame()
        spec = pd.read_csv(HYPOTHESIS_COMPARISONS)
        out = []
        for r in spec.itertuples():
            setting = None if (pd.isna(r.setting) or str(r.setting) == "") else str(r.setting)
            a = self.unit_values.get((r.unit, r.model, r.method_a, setting))
            b = self.unit_values.get((r.unit, r.model, r.method_b, setting))
            if a is None or b is None:
                out.append(dict(comparison_id=r.comparison_id, comparison=r.comparison, status="missing records"))
                continue
            d, lo, hi = paired_difference_ci(a, b, n_boot=10000, seed=0)
            out.append(dict(
                comparison_id=r.comparison_id, comparison=r.comparison, family=r.family,
                estimate=d, lo=lo, hi=hi, excludes_zero=bool((lo > 0) or (hi < 0)), status="ok",
            ))
        return pd.DataFrame(out)

    def statements(self) -> pd.DataFrame:
        out = []
        fr = self.R["pisabench_frames"]
        for model in ("C2B", "W5B", "CV5B"):
            a = self.unit_values.get(("pb_ks", model, "fgrpo", "full/G8/w0/u150"))
            b = self.unit_values.get(("pb_ks", model, "sibpo", "full/G8/w0/u150"))
            if a is not None and b is not None and len(fr):
                adv = a.mean(0) - b.mean(0)
                width = fr.sort_values("frame_id").sim_iqr_frames.to_numpy()
                out.append(dict(statement=f"Spearman(per-frame KS advantage SibPO over Flow-GRPO, simulated IQR), {model}",
                                value=round(float(Mx.spearman(adv, width)), 4)))
        sw = self.R["spread_matched_validation_sweep"]
        for m, g in sw.groupby("method") if len(sw) else []:
            agg = g.groupby(["guidance", "noise_multiplier"])[["generated_mean_pairwise_frames", "simulated_mean_pairwise_frames"]].sum()
            S = agg.generated_mean_pairwise_frames / agg.simulated_mean_pairwise_frames
            gsel, nsel = (S - 1).abs().idxmin()
            out.append(dict(statement=f"spread-matched setting of {m} (pooled S closest to 1)",
                            value=f"{gsel} x{nsel:g}", pooled_S=round(float(S.loc[(gsel, nsel)]), 4)))
        for model in ("C2B", "W5B", "CV5B", "C14B"):
            if hasattr(self, "readability"):
                n = int(self.readability[self.readability.model == model].passes_readability.sum())
                out.append(dict(statement=f"PAWBench readable scenes, {model}", value=n))
            p_fg = self.unit_values.get(("paw_tvd", model, "fgrpo", None))
            p_sb = self.unit_values.get(("paw_tvd", model, "sibpo", None))
            if p_fg is not None and p_sb is not None:
                wins = int((p_sb.mean(0) < p_fg.mean(0)).sum())
                out.append(dict(statement=f"PAWBench scenes where SibPO < Flow-GRPO TVD, {model}", value=f"{wins}/{p_sb.shape[1]}"))
            c_fg = self.unit_values.get(("cali", model, "fgrpo", None))
            c_sb = self.unit_values.get(("cali", model, "sibpo", None))
            if c_fg is not None and c_sb is not None:
                wins = int((c_sb.mean(0) < c_fg.mean(0)).sum())
                out.append(dict(statement=f"CaliBench scenes where SibPO < Flow-GRPO mnTV, {model}", value=f"{wins}/{c_sb.shape[1]}"))
        for m in ("rlvr_retrained", "dphrl", "sibpo"):
            if m in self._r2s_pairs:
                df_p = self._r2s_pairs[m]
                cent = 1.0 - 2.0 * np.abs(df_p.real_success_rate.to_numpy() - 0.5)
                err = np.abs(df_p.sim.to_numpy() - df_p.real_success_rate.to_numpy())
                out.append(dict(statement=f"Spearman(|sim - real|, centrality), {m}", value=round(float(Mx.spearman(err, cent)), 4)))
        return pd.DataFrame(out)

    def build(self):
        import gc
        for f in (self.pisabench, self.quintiles, self.physion, self.kubric, self.paw_cali, self.single_video, self.ivideogpt, self.appendix):
            f()
            if f in (self.quintiles, self.physion, self.kubric, self.paw_cali, self.single_video, self.ivideogpt):
                self._pb_index.cache_clear()
                self.pb_frames.cache_clear()
                self._ph_index.cache_clear()
                self.ph_videos.cache_clear()
                if hasattr(self.R, "_cache"):
                    for k in list(self.R._cache):
                        if k not in ("registry_evaluations", "registry_training_runs", "pisabench_frames"):
                            self.R._cache.pop(k, None)
                gc.collect()
        return pd.DataFrame(self.cells, columns=None if self.cells else ["table", "model", "method", "setting", "metric", "value"])


def render(cells: pd.DataFrame, out: Path):
    if not len(cells):
        return
    for t, g in cells.groupby("table"):
        g = g.copy()
        g["col"] = g.metric + np.where(g.setting.fillna("") != "", " [" + g.setting.fillna("") + "]", "")
        piv = g.pivot_table(index=["model", "method"], columns="col", values="value", aggfunc="first")
        name = t.replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
        with open(out / f"{name}.md", "w", encoding="utf-8") as f:
            f.write(f"# {t}\n\nComputed by sibpo.analysis.tables from the record tables listed in provenance.json.\n\n")
            f.write(piv.to_markdown(floatfmt=".4f"))
            f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paw_threshold", type=float, default=0.8)
    ap.add_argument("--paw_scope", choices=["model", "pass"], default="model")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = Records(*a.records)
    b = Builder(rec, a.paw_threshold, a.paw_scope)
    cells = b.build()
    cells.to_csv(out / "cells.csv", index=False)
    ivs = b.intervals()
    ivs.to_csv(out / "intervals.csv", index=False)
    cks = b.statements()
    cks.to_csv(out / "checks.csv", index=False)
    pd.DataFrame(b.missing).to_csv(out / "missing.csv", index=False)
    if hasattr(b, "readability"):
        b.readability.to_csv(out / "pawbench_scene_readability.csv", index=False)
    render(cells, out)
    tex_written = export_all_latex_tables(cells, rec["registry_training_runs"], out / "latex")
    (out / "provenance.json").write_text(json.dumps({
        "records": [str(Path(r).resolve()) for r in a.records],
        "paw_threshold": a.paw_threshold,
        "paw_scope": a.paw_scope,
        "num_cells": len(cells),
        "num_missing_passes": len(b.missing),
        "latex_tables": [p.name for p in tex_written],
    }, indent=2), encoding="utf-8")
    print(f"[tables] Computed {len(cells)} metric cells, {len(ivs)} hypothesis CIs, {len(tex_written)} LaTeX tables ({len(b.missing)} missing passes).")


if __name__ == "__main__":
    main()
