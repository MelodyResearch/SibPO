"""Stage 06 - reference record tables of every benchmark (after stages 02-05).

    python scripts/06_build_reference_records.py --all

Writes to $SIBPO_OUT/records/:
  kubric_training_pool, kubric_cells, kubric_test_scenes, kubric_reference_reruns
      from the Kubric manifests (stage 04) and the octile edges (stage 05)
  recorded_readout_check
      training readout vs simulator ground truth on 200 held-out recorded PISA drops (App. H)
  physion_stimuli, physion_human_responses
      Physion test labels and the human study of Bear et al. (2021)
  calibench_reference
      the official CaliBench scene distributions (third_party/CaliBench/constants.py) and the
      exact expected TVD of 32 calibrated samples
  pawbench_reference
      PAWBench calibration reference distributions and coverage label sets (scenes.jsonl)
  simpler_real_success_rates
      SIMPLER real-robot success rates (Table IV) of the five Real2Sim policies
(pisabench_frames / pisabench_reference_mc are written by stage 04, physicsiq_physical_variance
by the first Physics-IQ evaluation pass.)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.data.histories import data_root, load_manifest, resolve  # noqa: E402
from sibpo.eval.metrics import expected_tvd  # noqa: E402
from sibpo.readouts.binning import load_edges, to_cell, to_circular_cell  # noqa: E402
from sibpo.readouts.video_readouts import BOUNCE_CAP  # noqa: E402
from sibpo.records.io import RecordWriter  # noqa: E402

W = RecordWriter(Path(os.environ.get("SIBPO_OUT", "outputs")) / "records")


# ------------------------------------------------------------------------------------- Kubric
def _cell(fam, raw, edges):
    if raw is None:
        return 8 if fam != "bounce" else BOUNCE_CAP + 1          # no outcome -> last ordered cell
    if fam == "throw":
        return to_cell(raw, edges["throw"])
    if fam == "collide":
        return to_circular_cell(raw, edges["collide"])
    return min(int(raw), BOUNCE_CAP)


def kubric(root: Path):
    edges = {"throw": load_edges(root / "readouts" / "throw_edges.json"),
             "collide": load_edges(root / "readouts" / "collide_edges.json")}
    pool, scenes, reruns = [], [], []
    for fam in ("throw", "bounce", "collide"):
        for h in load_manifest(root / "manifests" / f"{fam}.jsonl"):
            if h.split != "train":
                continue
            pool.append(dict(family=fam, history_id=h.meta.get("scene_id", h.hid), visible_pose=h.meta.get("visible_pose"),
                             restitution=h.meta.get("restitution"), initial_speed_mps=h.meta.get("initial_speed_mps"),
                             mass_ratio=h.meta.get("mass_ratio"), outcome_value=h.meta.get("sim_record_raw")))
    for h in load_manifest(root / "manifests" / "kubric_test.jsonl"):
        sid = h.meta.get("scene_id", h.hid)
        scenes.append(dict(scene_id=sid, family=h.family, visible_pose=h.meta.get("visible_pose")))
        for k, (raw, p) in enumerate(zip(h.meta.get("resim_raw", []), h.meta.get("resim_params", []))):
            reruns.append(dict(scene_id=sid, rerun_idx=k, restitution=p.get("restitution"),
                               initial_speed_mps=p.get("initial_speed_mps"), mass_ratio=p.get("mass_ratio"),
                               outcome_value=raw, cell=_cell(h.family, raw, edges)))
    cells = []
    e = [-np.inf] + list(edges["throw"]) + [np.inf]
    cells += [dict(family="throw", cell=k, lower=e[k], upper=e[k + 1], definition="octile of recorded training values")
              for k in range(8)]
    ce = edges["collide"]
    e = [-np.inf] + list(ce["edges"]) + [np.inf]
    cells += [dict(family="collide", cell=k, lower=e[k], upper=e[k + 1],
                   definition=f"octile of recorded training exit angles, rotated by cut={ce['cut']:.4f} rad") for k in range(8)]
    cells += [dict(family="bounce", cell=k, lower=k, upper=k if k < BOUNCE_CAP else np.inf,
                   definition="bounce count" + (" (8 or more)" if k == BOUNCE_CAP else "")) for k in range(BOUNCE_CAP + 1)]
    W.write("kubric_training_pool", pool, shard="all")
    W.write("kubric_test_scenes", scenes, shard="all")
    W.write("kubric_reference_reruns", reruns, shard="all")
    W.write("kubric_cells", cells, shard="all")
    print(f"kubric: pool {len(pool)}, test scenes {len(scenes)}, reruns {len(reruns)}")


# ------------------------------------------------------------------------------------- App. H
def recorded_readout_check(root: Path, n: int = 200):
    """Simulator ground truth = first contact of the simulator's object mask with the ground line,
    measured exactly like the readout but on the rendered segmentation instead of point tracks."""
    from sibpo.eval.judges import mask_bottom_curve
    from sibpo.readouts import kinematics as K

    rows = []
    hs = [h for h in load_manifest(root / "manifests" / "falling.jsonl") if h.split == "val" and "record_masks" in h.meta]
    for h in hs[:n]:
        m = np.load(resolve(h.meta["record_masks"]))["masks"][:, 0]
        gm = np.load(resolve(h.meta["ground_mask0"]))["mask"] if h.meta.get("ground_mask0") else None
        by, cx, ok = mask_bottom_curve(m)
        gy = K.ground_row_from_mask(gm, np.nanmedian(cx)) if gm is not None else np.inf
        t, readable = K.first_contact_frame(by, ok, gy)
        gt = len(m) if t is None else t
        rows.append(dict(video_id=h.hid, simulator_landing_frame=int(gt) if readable else -1,
                         training_readout=int(h.meta.get("record_cell", -1))))
    W.write("recorded_readout_check", rows, shard="all")
    print(f"recorded_readout_check: {len(rows)} videos")


# ------------------------------------------------------------------------------------- Physion
def physion(root: Path):
    stim = [dict(video_id=h.meta.get("stimulus", h.hid), scenario=h.scenario.replace("physion_", ""),
                 true_contact=int(h.meta["label"])) for h in load_manifest(root / "manifests" / "physion_test.jsonl")]
    W.write("physion_stimuli", stim, shard="all")
    sc = {s["video_id"]: s["scenario"] for s in stim}
    rows, excl_col = [], None
    path = root / "physion" / "human_responses.csv"
    for r in csv.DictReader(open(path)):
        if r["stimulus"] not in sc:
            continue
        ex = r.get("excluded")
        rows.append(dict(scenario=sc[r["stimulus"]], participant_id=r["participant"],
                         excluded=int(ex) if ex not in (None, "") else 0, video_id=r["stimulus"],
                         response_contact=int(float(r["response"]) > 0.5)))
    W.write("physion_human_responses", rows, shard="all")
    n_p = len({r["participant_id"] for r in rows})
    n_x = len({r["participant_id"] for r in rows if r["excluded"]})
    print(f"physion: {len(stim)} stimuli, {len(rows)} responses, {n_p} participants ({n_x} excluded)")


# ------------------------------------------------------------------------------------- CaliBench / PAWBench
def calibench(root_cb: Path = ROOT / "third_party" / "CaliBench", n: int = 32):
    sys.path.insert(0, str(root_cb))
    import constants as K  # official scene set and reference pmfs

    rows = []
    for s in K.SCENES:
        p0 = np.asarray(K.SCENE_PMF[s], float)
        e = expected_tvd(n, p0)
        rows += [dict(scene_id=s, scene=s.replace("_", " "), outcome=k, reference_prob=float(p),
                      expected_tvd_32_calibrated=e) for k, p in enumerate(p0)]
    W.write("calibench_reference", rows, shard="all")
    print(f"calibench: {len(K.SCENES)} scenes")


def pawbench(root: Path):
    bench = root / "pawbench"
    manifest = json.loads((bench / "manifest.json").read_text())
    rows = []
    for line in (bench / manifest["scene_table"]).read_text().splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        if s["split"] == "calibration":
            for k, (lab, p) in enumerate(s["reference_distribution"].items()):
                rows.append(dict(scene_id=s["scene_id"], scene=s.get("title_en", s["scene_id"]), split="calibration",
                                 outcome=k, reference_prob=float(p)))
        else:   # coverage scenes list their legal outcomes; mass is uniform only to mark legality
            labs = s["outcome_labels"]
            rows += [dict(scene_id=s["scene_id"], scene=s.get("title_en", s["scene_id"]), split="coverage", outcome=k,
                          reference_prob=1.0 / len(labs)) for k in range(len(labs))]
    W.write("pawbench_reference", rows, shard="all")
    print(f"pawbench: {len({r['scene_id'] for r in rows})} scenes")


def simpler():
    from sibpo.integrations.rlvr_world.real2sim import POLICY_NAMES, TASK_NAMES
    path = data_root() / "simpler_real_success_rates.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(p, t) for p in POLICY_NAMES.values() for t in TASK_NAMES.values()}
    if len(rows) != len(expected) or {(r["policy"], r["task"]) for r in rows} != expected:
        raise ValueError(f"{path} must contain the 50 unique SIMPLER policy/task pairs")
    for row in rows:
        row["real_success_rate"] = float(row["real_success_rate"])
        if not 0 <= row["real_success_rate"] <= 1 or not row["source"]:
            raise ValueError(f"Invalid reference rate or missing source in {path}")
    W.write("simpler_real_success_rates", rows, shard="all")
    print(f"simpler: {len(rows)} policy-task pairs")


def main():
    ap = argparse.ArgumentParser()
    for k in ("kubric", "readout_check", "physion", "calibench", "pawbench", "simpler", "all"):
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args()
    root = data_root()
    if a.kubric or a.all:
        kubric(root)
    if a.readout_check or a.all:
        recorded_readout_check(root)
    if a.physion or a.all:
        physion(root)
    if a.calibench or a.all:
        calibench()
    if a.pawbench or a.all:
        pawbench(root)
    if a.simpler or a.all:
        simpler()


if __name__ == "__main__":
    main()
