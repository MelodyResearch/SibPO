"""Appendix J (does a method learn to fool its training readout?) and Table S8 annotation sheets.

agreement   For each Cosmos-2B run (full mixture, G = 8, three seeds) after 25 and 150 updates:
            200 validation drops, one generation each; the training readout (CoTracker3 landing
            frame) is compared with the official PISA mask judge (SAM 2) on the videos the judge
            can read.  -> records/readout_judge_agreement/<method>.csv
annotate    Table S8: 200 generations per checkpoint of Flow-GRPO / SibPO trained with flipped
            readouts (eta = 0, 0.15, 0.30); the sheet holds the readout before the flip, whether
            the training-time flip applies and the readout used for training, and two empty
            annotator columns (landing frame read by a person from the exported video).
            -> records/judge_readout_annotations/<method>.csv  +  videos under annotation/
merge       read the annotators' filled sheets (annotation/<method>__<seed>__<annotator>.csv with
            columns video_id, landing_frame) back into the records.

    python scripts/appendix_judge_agreement.py agreement --methods sft rlvr fgrpo oro_seg oro_flow oro_depth dynboost divgrpo dphrl sibpo_m0 sibpo
    python scripts/appendix_judge_agreement.py annotate
    python scripts/appendix_judge_agreement.py merge
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.config import to_dict  # noqa: E402
from sibpo.data.histories import history_tensor, load_manifest, resolve  # noqa: E402
from sibpo.eval.generate import load_eval_model  # noqa: E402
from sibpo.eval.judges import pisa_landing_frame  # noqa: E402
from sibpo.models.base import HistoryBatch  # noqa: E402
from sibpo.readouts.base import FlippedReadout  # noqa: E402
from sibpo.readouts.video_readouts import FallingReadout, _load_mask, _resize_mask  # noqa: E402
from sibpo.records.io import RecordWriter, load  # noqa: E402

OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))
SEEDS = ("s0", "s1", "s2")
S8 = {"fgrpo": 0.0, "fgrpo_judge015": 0.15, "fgrpo_judge030": 0.30, "sibpo": 0.0, "sibpo_judge015": 0.15, "sibpo_judge030": 0.30}


def _model(run_id, ckpt):
    rd = OUT / "runs" / run_id
    cfg = OmegaConf.load(rd / "config.yaml")
    return to_dict(cfg.model), str(rd / ckpt)


@torch.no_grad()
def _videos(run_id, ckpt, n, dev):
    mcfg, lora = _model(run_id, ckpt)
    wm = load_eval_model(mcfg, lora, dev)
    hs = [h for h in load_manifest("manifests/falling.jsonl") if h.split == "val"][:n]
    for h in hs:
        f = history_tensor(h, wm.height, wm.width, 1, wm.fps)
        v = wm.generate(HistoryBatch([h.hid], f[None], [h.prompt]), 1, seed=f"judge|{run_id}|{ckpt}")
        yield h, v, wm


def agreement(methods, n, dev):
    w = RecordWriter(OUT / "records")
    for m in methods:
        rows = []
        for s in SEEDS:
            rid = f"C2B/{m}/full/G8/u150/{s}"
            for ck, label in (("ckpt/update_0025.pt", 25), ("final.pt", 150)):
                ro = None
                for k, (h, v, wm) in enumerate(_videos(rid, ck, n, dev)):
                    ro = ro or FallingReadout(dev, wm.num_frames)
                    c = int(ro(v, [h.meta]).cells[0])
                    H, W = v.shape[2:4]
                    j = pisa_landing_frame(v[0], _resize_mask(_load_mask(resolve(h.meta["object_mask0"])), H, W),
                                           _resize_mask(_load_mask(resolve(h.meta["ground_mask0"])), H, W), dev)
                    rows.append(dict(method=m, checkpoint_update=label, seed=s, video_id=f"AV{k:03d}",
                                     official_judge_readable=int(j is not None),
                                     readout_agrees_with_judge=int(j is not None and c == min(j, ro.T))))
        w.write("readout_judge_agreement", rows, shard=m)
        print(m, pd.DataFrame(rows).query("official_judge_readable == 1").groupby("checkpoint_update").readout_agrees_with_judge.mean().to_dict())


def annotate(n, dev):
    import imageio.v3 as iio
    w = RecordWriter(OUT / "records")
    for m, eta in S8.items():
        rows = []
        for s in SEEDS:
            rid = f"C2B/{m}/full/G8/u150/{s}"
            flip = None
            for k, (h, v, wm) in enumerate(_videos(rid, "final.pt", n, dev)):
                base = FallingReadout(dev, wm.num_frames)
                flip = flip or FlippedReadout(base, eta, seed=int(s[1:])) if eta > 0 else None
                before = int(base(v, [h.meta]).cells[0])
                after = int(flip(v, [h.meta]).cells[0]) if flip is not None else before
                vid = f"JV{s}-{k:03d}"
                d = OUT / "annotation" / "videos" / m
                d.mkdir(parents=True, exist_ok=True)
                iio.imwrite(d / f"{vid}.mp4", v[0].cpu().numpy(), fps=wm.fps, codec="libx264", quality=9)
                rows.append(dict(method=m, flip_prob=eta, seed=s, video_id=vid, annotator_1=None, annotator_2=None,
                                 readout_before_flip=before, flipped=int(after != before), training_readout=after))
        w.write("judge_readout_annotations", rows, shard=m)
        print(f"{m}: {len(rows)} videos exported for annotation")


def merge():
    ann = load("judge_readout_annotations", OUT / "records", required=True)
    for k in (1, 2):
        parts = []
        for f in (OUT / "annotation").glob(f"*__annotator{k}.csv"):
            m, s, _ = f.stem.split("__")
            d = pd.read_csv(f, dtype={"video_id": str})
            parts.append(d.assign(method=m, seed=s))
        if parts:
            a = pd.concat(parts).rename(columns={"landing_frame": f"annotator_{k}"})
            ann = ann.drop(columns=f"annotator_{k}").merge(a[["method", "seed", "video_id", f"annotator_{k}"]],
                                                          on=["method", "seed", "video_id"], how="left")
    w = RecordWriter(OUT / "records")
    for m, g in ann.groupby("method"):
        w.write("judge_readout_annotations", g, shard=m)
    print(f"merged annotations: {int(ann.annotator_1.notna().sum())} / {int(ann.annotator_2.notna().sum())} of {len(ann)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["agreement", "annotate", "merge"])
    ap.add_argument("--methods", nargs="+", default=["sft", "rlvr", "fgrpo", "oro_seg", "oro_flow", "oro_depth", "dynboost",
                                                     "divgrpo", "dphrl", "sibpo_m0", "sibpo"])
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    dev = torch.device("cuda") if a.what != "merge" else None
    {"agreement": lambda: agreement(a.methods, a.n, dev), "annotate": lambda: annotate(a.n, dev), "merge": merge}[a.what]()


if __name__ == "__main__":
    main()
