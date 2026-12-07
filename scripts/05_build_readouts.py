"""Stage 05 - everything the frozen readouts need, computed ONCE before any training.

  1. ground masks for histories without a simulator floor mask (SAM 2, point on the floor)
  2. training readout of every RECORDED future at the training resolution / fps
  3. octile edges of the throw landing position and collision exit direction
     (recorded training videos of each family)
  4. record cells for every history, re-simulation cells for the Kubric test split
  5. readout error on 200 held-out recorded videos vs simulator ground truth (Appendix B)
  6. the Physion judge head (SlotFormer readout) fitted on the readout-fitting subset

    torchrun --nproc_per_node 8 scripts/05_build_readouts.py --step records     # 1-2, sharded
    python scripts/05_build_readouts.py --step edges                            # 3-5
    python scripts/05_build_readouts.py --step physion_judge                    # 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sibpo.data.histories import (FAMILIES, data_root, load_manifest, record_tensor, resolve,  # noqa: E402
                                  to_uint8_video, write_manifest)
from sibpo.readouts.binning import circular_octile_edges, octile_edges, save_edges, to_cell, to_circular_cell  # noqa: E402
from sibpo.readouts.video_readouts import BOUNCE_CAP  # noqa: E402
from sibpo.readouts.video_readouts import (BounceReadout, CollideReadout, FallingReadout,  # noqa: E402
                                           PhysionContactReadout, ThrowReadout)
from sibpo.train.common import setup_dist  # noqa: E402

H, W, T, FPS = 256, 448, 25, 16


def ground_mask_sam2(frame: np.ndarray, device) -> np.ndarray:
    from sibpo.readouts.trackers import segment_video
    Hh, Ww = frame.shape[:2]
    pts = [[Ww * 0.5, Hh * 0.97], [Ww * 0.2, Hh * 0.95], [Ww * 0.8, Hh * 0.95]]
    m = segment_video(torch.from_numpy(frame[None]), {1: {"points": pts, "labels": [1, 1, 1]}}, device)[1][0]
    return m


def step_records(rank, world, device):
    root = data_root()
    raw_readouts = {"falling": FallingReadout(device, T), "bounce": BounceReadout(device),
                    "physion": PhysionContactReadout(device)}
    for fam in FAMILIES:
        path = root / "manifests" / f"{fam}.jsonl"
        if not path.exists():
            continue
        hs = load_manifest(path)
        if fam in ("throw", "bounce", "collide"):
            hs += [h for h in load_manifest(root / "manifests" / "kubric_test.jsonl") if h.family == fam]
        out = {}
        for i, h in enumerate(hs):
            if i % world != rank:
                continue
            fps = h.meta.get("play_fps", FPS)
            rec = to_uint8_video(record_tensor(h, H, W, T, fps))
            if fam == "falling" and "ground_mask0" not in h.meta:
                gm = ground_mask_sam2(rec[0].numpy(), device)
                gp = Path(resolve(h.frames_path)).with_name(f"{h.hid}_ground_mask0.npz")
                np.savez_compressed(gp, mask=gm)
                h.meta["ground_mask0"] = str(gp)
            meta = {k: (resolve(v) if isinstance(v, str) and v.endswith(".npz") else v) for k, v in h.meta.items()}
            if fam in raw_readouts:
                res = raw_readouts[fam]([rec], [meta])
                raw = res.raw[0]
                out[h.hid] = {"raw": raw if not isinstance(raw, (np.bool_, bool)) else int(raw),
                              "cell": int(res.cells[0]), "ground_mask0": h.meta.get("ground_mask0")}
            else:  # throw / collide: raw value now, cell after the octile edges exist
                ro = ThrowReadout.__new__(ThrowReadout) if fam == "throw" else CollideReadout.__new__(CollideReadout)
                ro.device, ro.n_points, ro.contact_px = device, 64, 3.0
                out[h.hid] = {"raw": ro.measure(rec, meta)}
        p = root / "readouts" / f"records_{fam}_r{rank}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out))
        print(f"[rank {rank}] {fam}: {len(out)} records")


def step_edges():
    root = data_root()
    rec = {}
    for fam in FAMILIES:
        rec[fam] = {}
        for p in (root / "readouts").glob(f"records_{fam}_r*.json"):
            rec[fam].update(json.load(open(p)))
    # 3. octile edges from recorded TRAINING videos only
    edges = {}
    for fam in ("throw", "collide"):
        hs = [h for h in load_manifest(root / "manifests" / f"{fam}.jsonl") if h.split == "train"]
        vals = [rec[fam].get(h.hid, {}).get("raw") for h in hs]
        e = octile_edges(vals) if fam == "throw" else circular_octile_edges(vals)
        save_edges(root / "readouts" / f"{fam}_edges.json", e)
        edges[fam] = e
    # 4. record cells
    for fam in FAMILIES:
        path = root / "manifests" / f"{fam}.jsonl"
        if not path.exists():
            continue
        hs = load_manifest(path)
        for h in hs:
            r = rec[fam].get(h.hid)
            if r is None:
                continue
            h.meta["record_raw"] = r["raw"]
            if r.get("ground_mask0"):
                h.meta["ground_mask0"] = r["ground_mask0"]
            if "cell" in r:
                h.meta["record_cell"] = r["cell"]
            else:
                h.meta["record_cell"] = 8 if r["raw"] is None else (
                    to_cell(r["raw"], edges["throw"]) if fam == "throw" else to_circular_cell(r["raw"], edges["collide"]))
        write_manifest(path, [h for h in hs if "record_cell" in h.meta])
    test = load_manifest(root / "manifests" / "kubric_test.jsonl")
    for h in test:
        rr = h.meta.get("resim_raw", [])
        if h.family == "throw":
            h.meta["resim_cells"] = [to_cell(x, edges["throw"]) for x in rr if x is not None]
        elif h.family == "collide":
            h.meta["resim_cells"] = [to_circular_cell(x, edges["collide"]) for x in rr if x is not None]
        else:
            h.meta["resim_cells"] = [min(int(x), BOUNCE_CAP) for x in rr if x is not None]
    write_manifest(root / "manifests" / "kubric_test.jsonl", test)
    # 5. readout error vs simulator ground truth on 200 held-out (val) recorded videos
    errs = {}
    for fam in ("throw", "bounce", "collide"):
        hs = [h for h in load_manifest(root / "manifests" / f"{fam}.jsonl") if h.split == "val"][:200]
        ok = []
        for h in hs:
            gt = h.meta.get("sim_record_raw")
            if gt is None:
                continue
            gt_cell = (to_cell(gt, edges["throw"]) if fam == "throw" else
                       to_circular_cell(gt, edges["collide"]) if fam == "collide" else min(int(gt), BOUNCE_CAP))
            ok.append(int(h.meta["record_cell"] == gt_cell))
        errs[fam] = 1 - float(np.mean(ok)) if ok else None
    (root / "readouts" / "readout_error.json").write_text(json.dumps(errs, indent=2))
    print("edges + record cells written; readout error:", errs)


def step_physion_judge(device):
    from sibpo.eval.physion_judge import PhysionJudge, fit_readout
    import os
    root = data_root()
    hs = [h for h in load_manifest(root / "manifests" / "physion.jsonl")]
    judge = PhysionJudge(device)
    vids, labels = [], []
    for h in hs:
        fr = np.load(resolve(h.frames_path))["frames"]
        stride = max(1, int(round(h.fps / h.meta.get("play_fps", 8))))
        vids.append(fr[::stride])
        labels.append(int(h.meta["label"]))
    out = os.path.join(os.environ.get("SIBPO_CKPT", "checkpoints"), "physion_judge", "readout.pth")
    fit_readout(judge, vids, labels, out_path=out)
    print("physion judge head ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["records", "edges", "physion_judge"])
    a = ap.parse_args()
    rank, world, device = setup_dist()
    if a.step == "records":
        step_records(rank, world, device)
    elif a.step == "edges" and rank == 0:
        step_edges()
    elif a.step == "physion_judge" and rank == 0:
        step_physion_judge(device)


if __name__ == "__main__":
    main()
