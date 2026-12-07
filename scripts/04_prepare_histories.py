"""Stage 04 - turn every raw source into History manifests (one recorded future per history).

Inputs  (from stages 02 / 03):
  $SIBPO_DATA/raw/pisa/psft/...            PISA simulated drops (training_data/psft.zip)
  $SIBPO_DATA/raw/physion/<Scenario>_{readout_training,testing}_HDF5s/*.hdf5
  $SIBPO_DATA/raw/physion/readout_labels.csv, raw/physion/csv/** (human responses)
  $SIBPO_DATA/kubric/{throw,bounce,collide}/{train,val,test}/NNNNN/  (stage 03)
  $SIBPO_DATA/kubric/pisadist/test/NNNNN/                          (stage 03)
Outputs:
  $SIBPO_DATA/manifests/{falling,physion,throw,bounce,collide}.jsonl   training pool (+val split)
  $SIBPO_DATA/manifests/{physion_test,kubric_test}.jsonl               evaluation histories
  $SIBPO_DATA/pisabench_dist/frames.jsonl                              50 frames + 1,000 MC landing frames
  $SIBPO_DATA/physion/human_responses.csv

    python scripts/04_prepare_histories.py --all
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sibpo.data.histories import PHYSION_SCENARIOS, History, data_root, write_manifest  # noqa: E402

G_ACC = 9.81
VAL_FRACTION = 0.10           # 10% of training scenes held out for lr / KL selection
PHYSION_PREFIX = 45           # visible prefix: 1.5 s at 30 fps
PHYSION_PLAY_FPS = 8          # Physion futures are played at 8 fps inside the model (25 frames ~ 3 s)


def _split_by_scene(scene_ids, seed=0):
    ids = sorted(set(scene_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = int(round(VAL_FRACTION * len(ids)))
    return set(ids[:n_val])


# ---------------------------------------------------------------------------- PISA
def prepare_pisa(root: Path):
    src = root / "raw" / "pisa" / "psft"
    clips = sorted(p for p in src.rglob("*") if p.is_dir() and (any(p.glob("*.jpg")) or any(p.glob("*.png"))))
    val = _split_by_scene([c.name for c in clips])
    out = []
    from PIL import Image

    for c in clips:
        imgs = sorted(list(c.glob("*.jpg")) + list(c.glob("*.png")))
        frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in imgs])
        dst = root / "clips" / "falling" / f"{c.name}.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, frames=frames)
        meta = {}
        if (c / "mask.npz").exists():
            m = np.load(c / "mask.npz")["mask"]                      # [V, N, H, W]; dropping object is the last one
            mp = root / "clips" / "falling" / f"{c.name}_object_mask0.npz"
            np.savez_compressed(mp, mask=m[0, -1].astype(bool))
            np.savez_compressed(root / "clips" / "falling" / f"{c.name}_record_masks.npz", masks=m[:, -1:].astype(bool))
            meta.update(object_mask0=str(mp), record_masks=str(root / "clips" / "falling" / f"{c.name}_record_masks.npz"))
        info = json.load(open(c / "clip_info.json")) if (c / "clip_info.json").exists() else {}
        prompt = info.get("caption") or info.get("text") or info.get("prompt") or "An object falls."
        out.append(History(hid=f"pisa_{c.name}", family="falling", scenario="falling", source_scene=c.name,
                           split="val" if c.name in val else "train", prompt=prompt, frames_path=str(dst),
                           num_history_frames=1, fps=16.0, num_cond_latent_frames=1, meta=meta))
    write_manifest(root / "manifests" / "falling.jsonl", out)
    print(f"falling: {len(out)} histories")


# ---------------------------------------------------------------------------- Physion
def _physion_trial(h5path):
    """Read one Physion (TDW) HDF5 trial -> frames, agent/patient masks at the prefix end, label."""
    import h5py
    from PIL import Image

    with h5py.File(h5path, "r") as f:
        keys = sorted(f["frames"].keys())
        frames = np.stack([np.asarray(Image.open(io.BytesIO(f["frames"][k]["images"]["_img"][()])).convert("RGB")) for k in keys])
        ids = [np.asarray(Image.open(io.BytesIO(f["frames"][k]["images"]["_id"][()])).convert("RGB")) for k in (keys[0], keys[min(PHYSION_PREFIX - 1, len(keys) - 1)])]
        st = f["static"]
        colors = st["object_segmentation_colors"][()]
        obj_ids = list(st["object_ids"][()])
        agent = int(st["target_id"][()]) if "target_id" in st else None
        patient = int(st["zone_id"][()]) if "zone_id" in st else None
        label = bool(st["does_target_contact_zone"][()]) if "does_target_contact_zone" in st else None
    def mask_of(oid, idmap):
        if oid is None or oid not in obj_ids:
            return None
        c = colors[obj_ids.index(oid)]
        return np.all(idmap == c[None, None, :], axis=-1)
    am = mask_of(agent, ids[1])
    pm = mask_of(patient, ids[1])
    if am is None or pm is None:                       # fallback: red / yellow colour thresholds
        last = frames[min(PHYSION_PREFIX - 1, len(frames) - 1)].astype(int)
        am = (last[..., 0] > 150) & (last[..., 1] < 80) & (last[..., 2] < 80)
        pm = (last[..., 0] > 150) & (last[..., 1] > 150) & (last[..., 2] < 80)
    return frames, am, pm, label


def prepare_physion(root: Path):
    labels = {}
    lab_csv = root / "raw" / "physion" / "readout_labels.csv"
    if lab_csv.exists():
        for r in csv.reader(open(lab_csv)):
            if len(r) >= 2 and r[0]:
                labels[r[0]] = r[1].strip().lower() == "true"
    train, test = [], []
    for sc in PHYSION_SCENARIOS:
        Sc = sc.capitalize()
        for subset, bucket in (("readout_training", train), ("testing", test)):
            files = sorted(glob.glob(str(root / "raw" / "physion" / f"{Sc}_{subset}_HDF5s" / "**" / "*.hdf5"), recursive=True))
            val = _split_by_scene([Path(f).stem.rsplit("_", 1)[0] for f in files]) if subset == "readout_training" else set()
            for fpath in files:
                stem = Path(fpath).stem
                frames, am, pm, label = _physion_trial(fpath)
                if label is None:
                    label = labels.get(stem)
                if label is None:
                    continue
                dst = root / "clips" / "physion" / f"{stem}.npz"
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dst, frames=frames)
                mp = {}
                for name, m in (("agent", am), ("patient", pm)):
                    p = root / "clips" / "physion" / f"{stem}_{name}_mask0.npz"
                    np.savez_compressed(p, mask=m)
                    mp[f"{name}_mask0"] = str(p)
                split = "test" if subset == "testing" else ("val" if stem.rsplit("_", 1)[0] in val else "train")
                bucket.append(History(hid=f"physion_{stem}", family="physion", scenario=f"physion_{sc}",
                                      source_scene=stem.rsplit("_", 1)[0], split=split,
                                      prompt=f"Does the red object touch the yellow object? {Sc} scenario.",
                                      frames_path=str(dst), num_history_frames=PHYSION_PREFIX, fps=30.0,
                                      num_cond_latent_frames=2,
                                      meta=dict(mp, label=int(label), stimulus=stem, play_fps=PHYSION_PLAY_FPS)))
    write_manifest(root / "manifests" / "physion.jsonl", train)
    write_manifest(root / "manifests" / "physion_test.jsonl", test)
    _physion_humans(root)
    print(f"physion: {len(train)} train/val, {len(test)} test")


def _physion_humans(root: Path):
    """Flatten the released human responses into stimulus, participant, response."""
    rows = []
    for f in glob.glob(str(root / "raw" / "physion" / "csv" / "**" / "*.csv"), recursive=True):
        if "human" not in f.lower():
            continue
        for r in csv.DictReader(open(f)):
            stim = r.get("stim_ID") or r.get("stimulus") or r.get("stim_id")
            resp = r.get("response") or r.get("responses")
            pid = r.get("gameID") or r.get("participant") or r.get("prolificIDAnon") or r.get("iterationName")
            if stim and resp is not None and pid:
                val = 1 if str(resp).strip().lower() in ("yes", "1", "true") else 0
                rows.append({"stimulus": Path(stim).stem.replace("_img", ""), "participant": pid, "response": val})
    out = root / "physion" / "human_responses.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stimulus", "participant", "response"])
        w.writeheader()
        w.writerows(rows)
    print(f"physion humans: {len(rows)} responses")


# ---------------------------------------------------------------------------- Kubric
def prepare_kubric(root: Path):
    test = []
    for fam in ("throw", "bounce", "collide"):
        hs = []
        for split in ("train", "val", "test"):
            for d in sorted((root / "kubric" / fam / split).glob("[0-9]*")):
                if not (d / "meta.json").exists():
                    continue
                m = json.load(open(d / "meta.json"))
                meta = {"object_mask0": str(d / "object_mask0.npz"), "ground_mask0": str(d / "ground_mask0.npz"),
                        "record_masks": str(d / "record_masks.npz"), "sim_record_raw": m.get("record_raw")}
                if (d / "target_mask0.npz").exists():
                    meta["target_mask0"] = str(d / "target_mask0.npz")
                if "throw_dir_xy" in m:
                    meta["throw_dir_xy"] = m["throw_dir_xy"]
                if "resim_raw" in m:
                    meta["resim_raw"] = m["resim_raw"]
                    meta["resim_params"] = m.get("resim_params", [])
                for k in ("visible_pose", "restitution", "initial_speed_mps", "mass_ratio"):
                    if k in m:
                        meta[k] = m[k]
                meta["scene_id"] = f"KS-{fam[:2]}{d.name}" if split == "test" else f"KT-{fam[:2]}{d.name}"
                h = History(hid=f"{fam}_{split}_{d.name}", family=fam, scenario=fam, source_scene=f"{fam}_{d.name}",
                            split=split, prompt=m["prompt"], frames_path=str(d / "frames.npz"), num_history_frames=1,
                            fps=16.0, num_cond_latent_frames=1, meta=meta)
                (test if split == "test" else hs).append(h)
        write_manifest(root / "manifests" / f"{fam}.jsonl", hs)
        print(f"{fam}: {len(hs)} train/val")
    write_manifest(root / "manifests" / "kubric_test.jsonl", test)
    print(f"kubric test: {len(test)} scenes")


# ---------------------------------------------------------------------------- PisaBench distribution protocol
PISA_FPS = 24.0                  # landing times are quantised at 24 frames per second
DEPTH_RANGE = (2.0, 18.0)        # depths consistent with the first frame (Figure S1)
CAMERA_RANGE = (0.4, 0.6)        # camera height of the generator (Appendix C)


def mc_landing(tan_elev: float, f_px: float, cy: float, H: int, n=1000, seed=0):
    """Monte Carlo of the simulator: depth Z ~ U(2, 18) and camera height c ~ U(0.4, 0.6); the
    object's bottom seen at elevation tan_elev starts at height Y = c + Z tan_elev and falls
    freely; t = sqrt(2Y/g), landing frame = ceil(24 t).  A depth is admissible when the ground
    point below the object is inside the image (row cy + f c / Z < H); rejected draws are redrawn."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        Z = rng.uniform(*DEPTH_RANGE, size=2 * n)
        c = rng.uniform(*CAMERA_RANGE, size=2 * n)
        ok = cy + f_px * c / Z < H
        for z, ch in zip(Z[ok], c[ok]):
            Y = ch + z * tan_elev
            t = float(np.sqrt(2 * Y / G_ACC))
            out.append(dict(depth_m=round(float(z), 3), camera_height_m=round(float(ch), 3), drop_height_m=round(float(Y), 4),
                            landing_time_s=round(t, 5), landing_frame=int(np.ceil(t * PISA_FPS - 1e-9))))
            if len(out) == n:
                break
    return out


def prepare_pisadist_val(root: Path):
    """60 validation frames of the same protocol for spread matching (scripts/12_spread_match.py)."""
    from PIL import Image
    rows = []
    for i, d in enumerate(sorted((root / "kubric" / "pisadist" / "val").glob("[0-9]*"))[:60]):
        m = json.load(open(d / "meta.json"))
        fr = np.load(d / "frames.npz")["frames"]
        img = root / "pisabench_dist_val" / f"{i:02d}.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr[0]).save(img)
        mask = np.load(d / "object_mask0.npz")["mask"]
        v_meas = float(np.nonzero(mask.any(1))[0].max())
        tan_elev = (m["cy"] - v_meas) / m["focal_px"]
        lf = [x["landing_frame"] for x in mc_landing(tan_elev, m["focal_px"], m["cy"], fr.shape[1], seed=10_000 + i)]
        rows.append(dict(frame_id=f"VS{i:02d}", id=f"pisadist_val_{i:02d}", image=str(img), prompt=m["prompt"],
                         object_mask0=str(d / "object_mask0.npz"), ground_mask0=str(d / "ground_mask0.npz"),
                         sim_landing_frames=lf))
    with open(root / "pisabench_dist_val" / "frames.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"pisabench_dist_val: {len(rows)} validation frames")


def prepare_pisadist(root: Path):
    """50 rendered first frames + 1,000 Monte Carlo landing frames each, written as the
    record tables pisabench_frames / pisabench_reference_mc and the eval manifest."""
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sibpo.eval.metrics import grouped_iqr, mean_pairwise_abs
    from sibpo.records.io import RecordWriter

    rows, frames_tab, mc_tab = [], [], []
    for i, d in enumerate(sorted((root / "kubric" / "pisadist" / "test").glob("[0-9]*"))[:50]):
        m = json.load(open(d / "meta.json"))
        fr = np.load(d / "frames.npz")["frames"]
        H = fr.shape[1]
        img = root / "pisabench_dist" / f"{i:02d}.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr[0]).save(img)
        mask = np.load(d / "object_mask0.npz")["mask"]
        v_meas = float(np.nonzero(mask.any(1))[0].max())                  # measured bottom row
        tan_elev = (m["cy"] - v_meas) / m["focal_px"]
        mc = mc_landing(tan_elev, m["focal_px"], m["cy"], H, seed=i)
        lf = [x["landing_frame"] for x in mc]
        mc_tab += [dict(frame_id=i, mc_idx=k, **x) for k, x in enumerate(mc)]
        frames_tab.append(dict(frame_id=i, object=m["prompt"].replace("A ", "", 1).replace(" falls.", ""),
                               image_elevation_tan=round(tan_elev, 5), depth_min_m=min(x["depth_m"] for x in mc),
                               depth_max_m=max(x["depth_m"] for x in mc), sim_iqr_frames=grouped_iqr(lf),
                               sim_mean_pairwise_frames=mean_pairwise_abs(lf), sim_width_quintile=0))
        rows.append(dict(frame_id=i, id=f"pisadist_{i:02d}", image=str(img), prompt=m["prompt"],
                         object_mask0=str(d / "object_mask0.npz"), ground_mask0=str(d / "ground_mask0.npz"),
                         camera_height=m["camera_height"], focal_px=m["focal_px"], cy=m["cy"], bottom_row=v_meas))
    ft = pd.DataFrame(frames_tab)
    ft["sim_width_quintile"] = pd.qcut(ft.sim_iqr_frames.rank(method="first"), 5, labels=False).astype(int) + 1
    w = RecordWriter(Path(os.environ.get("SIBPO_OUT", "outputs")) / "records")
    w.write("pisabench_frames", ft, shard="all")
    w.write("pisabench_reference_mc", pd.DataFrame(mc_tab), shard="all")
    with open(root / "pisabench_dist" / "frames.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"pisabench_dist: {len(rows)} frames, {len(mc_tab)} Monte Carlo landing frames")


def main():
    ap = argparse.ArgumentParser()
    for k in ("pisa", "physion", "kubric", "pisadist", "all"):
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args()
    root = data_root()
    if a.pisa or a.all:
        prepare_pisa(root)
    if a.physion or a.all:
        prepare_physion(root)
    if a.kubric or a.all:
        prepare_kubric(root)
    if a.pisadist or a.all:
        prepare_pisadist(root)
        prepare_pisadist_val(root)


if __name__ == "__main__":
    main()
