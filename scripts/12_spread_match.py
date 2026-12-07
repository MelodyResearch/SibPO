"""Stage 12 - spread-matched deployment controls (dagger rows of Table 1, Appendix C).

For the base model and Flow-GRPO (Cosmos-2B), search guidance in {0.5, 0.75, 1} w0 and the
sampler-noise multiplier in {1, 1.2, ..., 2} on the 60 validation frames of the PisaBench
protocol (32 generations each, PISA mask judge) and keep the setting whose pooled readout
dispersion ratio S = sum generated / sum simulated mean pairwise distance is closest to one.

    python scripts/12_spread_match.py                       # both methods, writes
        records/spread_matched_validation_sweep/<method>.csv  and  selection/spread_match.json
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.config import CONF, to_dict  # noqa: E402
from sibpo.data.histories import resolve  # noqa: E402
from sibpo.eval.benchmarks import _frames_from_image, _rs, to_protocol_frame  # noqa: E402
from sibpo.eval.generate import DeploySetting, generate_videos, load_eval_model  # noqa: E402
from sibpo.eval.judges import pisa_landing_frame  # noqa: E402
from sibpo.eval.metrics import mean_pairwise_abs  # noqa: E402
from sibpo.records.io import RecordWriter  # noqa: E402

OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))
GRID = list(itertools.product((0.5, 0.75, 1.0), (1.0, 1.2, 1.4, 1.6, 1.8, 2.0)))


@torch.no_grad()
def sweep(method: str, n_gen: int, dev) -> list[dict]:
    if method == "base":
        mcfg, lora = OmegaConf.load(CONF / "models" / "cosmos25_2b.yaml"), None
    else:
        rd = OUT / "runs" / "C2B/fgrpo/full/G8/u150/s0"
        mcfg, lora = OmegaConf.load(rd / "config.yaml").model, str(rd / "final.pt")
    full = OmegaConf.load(CONF / "models" / "cosmos25_2b.yaml")
    ev = to_dict(full.get("eval_model", {})) if "eval_model" in full else {}
    m = to_dict(mcfg)
    wm = load_eval_model(m, lora, dev, ev.get("height", m["height"]), ev.get("width", m["width"]), 33)
    frames = [json.loads(l) for l in open(resolve("pisabench_dist_val/frames.jsonl"))]
    rows = []
    for gm, nm in GRID:
        st = DeploySetting("sde", gm, None, nm)
        for fr in frames:
            f0 = _frames_from_image(resolve(fr["image"]), wm.height, wm.width)
            vids = generate_videos(wm, f0, fr["prompt"], fr["id"], n_gen, f"spread|{fr['id']}", st)
            H, W = vids.shape[2:4]
            obj = _rs(np.load(resolve(fr["object_mask0"]))["mask"], H, W)
            ground = _rs(np.load(resolve(fr["ground_mask0"]))["mask"], H, W)
            lf = [pisa_landing_frame(torch.from_numpy(v), obj, ground, dev) for v in vids]
            lf = [to_protocol_frame(k, wm.fps) for k in lf if k is not None]
            rows.append(dict(method=method, guidance=f"{gm:g}w0", noise_multiplier=nm, validation_scene=fr["frame_id"],
                             generated_mean_pairwise_frames=mean_pairwise_abs(lf),
                             simulated_mean_pairwise_frames=mean_pairwise_abs(fr["sim_landing_frames"])))
    return rows


def select(rows: list[dict]) -> dict:
    best = None
    for gm, nm in GRID:
        r = [x for x in rows if x["guidance"] == f"{gm:g}w0" and x["noise_multiplier"] == nm]
        S = sum(x["generated_mean_pairwise_frames"] for x in r) / sum(x["simulated_mean_pairwise_frames"] for x in r)
        if best is None or abs(S - 1) < abs(best["S"] - 1):
            best = dict(guidance_mult=gm, noise_mult=nm, S=S)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["base", "fgrpo"])
    ap.add_argument("--n_gen", type=int, default=32)
    a = ap.parse_args()
    dev = torch.device("cuda")
    sel_path = OUT / "selection" / "spread_match.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    for m in a.methods:
        rows = sweep(m, a.n_gen, dev)
        RecordWriter(OUT / "records").write("spread_matched_validation_sweep", rows, shard=m)
        sel[m] = select(rows)
        print(f"{m}: guidance {sel[m]['guidance_mult']} x w0, noise x{sel[m]['noise_mult']} (pooled S = {sel[m]['S']:.3f})")
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text(json.dumps(sel, indent=2))
    print("re-run scripts/09_build_registry.py to fill the selected settings into the registry")


if __name__ == "__main__":
    main()
