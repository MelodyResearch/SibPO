"""Record tables, protocol metrics, registry, and the table/LaTeX builder (CPU, no model weights)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sibpo.analysis.latex_tables import export_all_latex_tables
from sibpo.analysis.matrix import checkpoint_for, evaluation_plan, training_plan
from sibpo.analysis.tables import Builder
from sibpo.eval import metrics as M
from sibpo.records.io import Records, RecordWriter, load
from sibpo.records.schema import TABLES

REF = os.environ.get("SIBPO_REFERENCE_RECORDS")


def test_grouped_quantile_and_iqr():
    x = [10] * 25 + [11] * 50 + [12] * 25
    assert M.grouped_quantile(x, 0.25) == pytest.approx(10.0)
    assert M.grouped_quantile(x, 0.75) == pytest.approx(11.0)
    assert M.grouped_iqr(x) == pytest.approx(1.0)
    assert M.grouped_quantile([5] * 10, 0.5) == pytest.approx(4.5)


def test_ks_keeps_unreadable_in_denominator():
    ref = np.arange(10)
    assert M.ks_ordered(ref, ref) == 0.0
    assert M.ks_ordered(np.arange(10), ref, n_total=20) == pytest.approx(0.5)
    assert M.ks_ordered([], ref, n_total=5) == 1.0


def test_mean_pairwise_matches_bruteforce():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 20, 37)
    bf = np.abs(x[:, None] - x[None]).sum() / (len(x) * (len(x) - 1))
    assert M.mean_pairwise_abs(x) == pytest.approx(bf)


def test_expected_tvd_matches_monte_carlo():
    p = np.array([0.5, 0.3, 0.2])
    rng = np.random.default_rng(1)
    s = rng.multinomial(32, p, size=40000) / 32
    mc = 0.5 * np.abs(s - p).sum(1).mean()
    assert M.expected_tvd(32, p) == pytest.approx(mc, abs=2e-3)


def test_calibench_protocol_and_official():
    ref = pd.DataFrame(dict(outcome=[0, 1], reference_prob=[0.5, 0.5], expected_tvd_32_calibrated=[M.expected_tvd(32, [0.5, 0.5])] * 2))
    perfect = ["0"] * 16 + ["1"] * 16
    r = M.calibench_scene(perfect, ref)
    assert r["mntv"] == pytest.approx(-ref.expected_tvd_32_calibrated[0])
    allbad = ["-1"] * 32
    assert M.calibench_scene(allbad, ref)["mntv"] == pytest.approx(1 - ref.expected_tvd_32_calibrated[0])
    assert M.calibench_scene(allbad, ref)["mntv_official"] == 1.0
    imp = ["K"] * 16 + ["0"] * 16
    assert M.calibench_scene(imp, ref)["mntv"] == pytest.approx(0.5 - ref.expected_tvd_32_calibrated[0])


def test_physion_fair_brier_and_kappa():
    cont = pd.DataFrame(dict(video_id=["a"] * 8 + ["b"] * 8, readout_prob=[0.9] * 6 + [0.1] * 2 + [0.2] * 8))
    stim = pd.DataFrame(dict(video_id=["a", "b"], scenario=["x", "x"], true_contact=[1, 0]))
    v = M.physion_video_stats(cont, stim).set_index("video_id")
    f = 6 / 8
    assert v.loc["a", "fair_brier"] == pytest.approx((f - 1) ** 2 - f * (1 - f) / 7)
    assert v.loc["b", "fair_brier"] == pytest.approx(0.0)
    assert M.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)


def test_kubric_unreadable_is_last_cell():
    assert M.kubric_scene_ks([-1] * 4, [7] * 4, n_cells=8) == pytest.approx(1.0)
    assert M.kubric_scene_ks([7, 7, 7, 7], [7] * 4, n_cells=8) == 0.0


def test_real2sim_rho_is_per_task_spearman():
    real = pd.DataFrame(dict(policy=list("ABC") * 2, task=["t1"] * 3 + ["t2"] * 3, real_success_rate=[0.1, 0.5, 0.9, 0.9, 0.5, 0.1]))
    rows = []
    for (p, t), r in zip(real[["policy", "task"]].itertuples(index=False), real.real_success_rate):
        rows += [dict(policy=p, task=t, rollout_idx=k, success=int(k < round(20 * r))) for k in range(20)]
    out = M.real2sim(pd.DataFrame(rows), real)
    assert out["rho"] == pytest.approx(1.0)
    assert out["mae"] == pytest.approx(0.0)


def test_registry_size_and_keys():
    tr, ev = pd.DataFrame(training_plan()), pd.DataFrame(evaluation_plan())
    assert len(tr) == 555 and tr.run_id.is_unique
    assert len(ev) == 1428 and ev.eval_id.is_unique
    assert ev.groupby("benchmark").size().to_dict() == {
        "Kubric-distributional": 159, "PAWBench+CaliBench": 159, "Physion-OCP": 525, "PisaBench-distribution": 397,
        "iVideoGPT RT-1 + Real2Sim": 25, "single-video (PisaBench real)": 4,
        "single-video (PisaBench real, Physics-IQ, VBench-I2V)": 159,
    }


def test_checkpoint_resolution():
    assert checkpoint_for(dict(training_run_id="C2B/sibpo/full/G8/u150/s0", checkpoint_update=150)) == "final.pt"
    assert checkpoint_for(dict(training_run_id="C2B/sibpo/full/G8/u150/s0", checkpoint_update=25)) == "ckpt/update_0025.pt"
    assert checkpoint_for(dict(training_run_id="C2B/fgrpo/restart/G8/u50/s1", checkpoint_update=175)) == "ckpt/update_0025.pt"
    assert checkpoint_for(dict(training_run_id="C2B/sibpo/continue/G8/u300/s2", checkpoint_update=450)) == "final.pt"
    assert checkpoint_for(dict(training_run_id="none (no post-training)", checkpoint_update=150)) is None


def test_writer_roundtrip_sharded_and_flat(tmp_path):
    w = RecordWriter(tmp_path / "a")
    rows = [dict(eval_id=e, frame_id=str(f), gen_idx=g, landing_frame=10 + g) for e in ("PB0001", "PB0002") for f in range(2) for g in range(3)]
    w.write("pisabench_generations", rows)
    assert sorted(p.name for p in (tmp_path / "a" / "pisabench_generations").iterdir()) == ["PB0001.csv", "PB0002.csv"]
    w.write("pisabench_generations", [dict(rows[0], landing_frame=99)], shard="PB0001b")
    df = load("pisabench_generations", tmp_path / "a")
    assert len(df) == 12 and 99 in df.landing_frame.values


def _synthetic_pisabench(root: Path, shift: dict):
    rng = np.random.default_rng(0)
    w = RecordWriter(root)
    mc, fr = [], []
    for f in range(50):
        lf = np.ceil(np.sqrt(2 * (0.5 + rng.uniform(2, 18, 1000) * 0.05) / 9.81) * 24).astype(int)
        mc += [dict(frame_id=f, mc_idx=k, depth_m=0, camera_height_m=0, drop_height_m=0, landing_time_s=0, landing_frame=x) for k, x in enumerate(lf)]
        fr.append(dict(frame_id=f, object="o", image_elevation_tan=0, depth_min_m=2, depth_max_m=18,
                       sim_iqr_frames=M.grouped_iqr(lf), sim_mean_pairwise_frames=M.mean_pairwise_abs(lf), sim_width_quintile=1 + f // 10))
    w.write("pisabench_reference_mc", mc, shard="all")
    w.write("pisabench_frames", fr, shard="all")
    w.write("registry_training_runs", training_plan(), shard="all")
    ev, gen = [], []
    i = 0
    for method, d in shift.items():
        for s in ("s0", "s1", "s2"):
            i += 1
            eid = f"PB{i:04d}"
            ev.append(dict(eval_id=eid, benchmark="PisaBench-distribution", model="C2B", method=method, data_regime="full",
                           group_size="G8", deployment="w0", checkpoint_update=150, seed=s, n_units="50", n_gen_per_unit="128",
                           heldout_scenario=None, guidance="1.0w0", sampler="stochastic", sampler_noise_multiplier=1.0,
                           training_run_id=f"C2B/{method}/full/G8/u150/{s}", source=None))
            m = pd.DataFrame(mc)
            for f in range(50):
                pool = m[m.frame_id == f].landing_frame.to_numpy()
                g = rng.choice(pool, 128) + d
                gen += [dict(eval_id=eid, frame_id=f, gen_idx=k, landing_frame=int(x)) for k, x in enumerate(g)]
    w.write("registry_evaluations", ev, shard="all")
    w.write("pisabench_generations", gen)


def test_tables_and_latex_from_synthetic_records(tmp_path):
    _synthetic_pisabench(tmp_path, {"sibpo": 0, "fgrpo": 3})
    rec = Records(tmp_path)
    b = Builder(rec)
    cells = b.build()
    pb = cells[cells.table == "PisaBench"].set_index(["method", "metric"]).value
    assert pb[("sibpo", "KS")] < 0.1 < pb[("fgrpo", "KS")]
    assert 0.8 < pb[("sibpo", "IQR ratio")] < 1.25
    q = cells[cells.table == "App.F quintiles"]
    assert len(q) == 10
    tex_dir = tmp_path / "tex"
    export_all_latex_tables(cells, rec["registry_training_runs"], tex_dir)
    assert (tex_dir / "Table1.tex").exists() and (tex_dir / "Table2.tex").exists()


def test_schema_covers_every_record_table():
    assert len(TABLES) == 35
    assert all(t.key and set(t.key) <= set(t.columns) for t in TABLES.values())
