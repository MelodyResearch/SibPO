"""Appendix E - released PISA Open-Sora checkpoints (PSFT, ORO Seg / Flow / Depth).

1. ``--make_prompts DIR``: PISA prompt files (``<prompt>{"reference_path": ..., "mask_strategy": "0"}``)
   for the 50 PisaBench-distribution frames (square 256 crop, 128 lines each) and the 361 real drops.
2. run PISA's own sampler (scripts/inference.py, 32 frames, 16 fps, 256 x 256) - see
   scripts/appendix_released_pisa.sh;
3. ``--score DIR --eval_id ID --which dist|real``: records of the registry pass ID - landing
   frames with our PISA-mask judge (dist), official trajectory metrics with PISA's eval.py (real).
PISA saves samples in prompt order as sample_<i>.mp4 (``process_results.py`` layout).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..data.histories import resolve
from .judges import pisa_landing_frame

N_GEN = 128
PISA_FPS = 16.0            # PISA's sampler: 32 frames at 16 fps


def _square(img: Image.Image, size=256) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BICUBIC)


def _sq_mask(m: np.ndarray, size=256) -> np.ndarray:
    H, W = m.shape
    s = min(H, W)
    m = m[(H - s) // 2:(H - s) // 2 + s, (W - s) // 2:(W - s) // 2 + s]
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (torch.nn.functional.interpolate(t, size=(size, size), mode="nearest")[0, 0] > 0.5).numpy()


def make_prompts(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    frames = [json.loads(l) for l in open(resolve("pisabench_dist/frames.jsonl"))]
    lines, index = [], []
    for fr in frames:
        p = out / f"{fr['id']}.jpg"
        _square(Image.open(resolve(fr["image"])).convert("RGB")).save(p, quality=95)
        for k in range(N_GEN):
            lines.append(fr["prompt"] + json.dumps({"reference_path": str(p.resolve()), "mask_strategy": "0"}))
            index.append(fr["id"])
    (out / "dist_prompts.txt").write_text("\n".join(lines))
    (out / "dist_index.json").write_text(json.dumps(index))
    real = sorted(Path(resolve("pisabench/real_256")).iterdir())
    rl = [json.load(open(c / "clip_info.json")).get("caption", "An object falls.") +
          json.dumps({"reference_path": str((c / "00000.jpg").resolve()), "mask_strategy": "0"}) for c in real]
    (out / "real_prompts.txt").write_text("\n".join(rl))
    print(f"wrote {len(lines)} distribution prompts and {len(rl)} real prompts to {out}")


def score(root: Path, eval_id: str, device, which: str):
    """Write the records of one released-checkpoint pass: PisaBench-distribution landing frames
    (``which='dist'``) or the official PISA trajectory metrics on the 361 real drops ('real')."""
    import imageio.v3 as iio

    from ..records.io import RecordWriter
    from .benchmarks import EvalCtx, eval_pisabench_real, to_protocol_frame

    w = RecordWriter()
    if which == "dist":
        frames = {json.loads(l)["id"]: json.loads(l) for l in open(resolve("pisabench_dist/frames.jsonl"))}
        index = json.load(open(root / "prompts" / "dist_index.json"))
        rows, k = [], {}
        for i, fid in enumerate(index):
            v = iio.imread(root / "dist" / f"sample_{i}.mp4")
            fr = frames[fid]
            obj = _sq_mask(np.load(resolve(fr["object_mask0"]))["mask"], v.shape[1])
            gr = _sq_mask(np.load(resolve(fr["ground_mask0"]))["mask"], v.shape[1])
            land = pisa_landing_frame(torch.from_numpy(v), obj, gr, device)
            g = k.setdefault(fid, 0)
            k[fid] += 1
            rows.append(dict(eval_id=eval_id, frame_id=fr["frame_id"], gen_idx=g,
                             landing_frame=-1 if land is None else to_protocol_frame(land, PISA_FPS)))
        w.write("pisabench_generations", rows, shard=eval_id)
        print(eval_id, f"{len(rows)} landing frames recorded")
    else:
        real = sorted(Path(resolve("pisabench/real_256")).iterdir())
        vids = {c.name: iio.imread(root / "real" / f"sample_{i}.mp4") for i, c in enumerate(real)}

        class _Fps:
            fps = PISA_FPS
        eval_pisabench_real(_Fps(), EvalCtx(eval_id, "-", writer=w), device, generator=lambda c, _cap: vids[c.name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_prompts", default=None)
    ap.add_argument("--score", default=None)
    ap.add_argument("--eval_id", default=None)
    ap.add_argument("--which", choices=["dist", "real"], default="dist")
    a = ap.parse_args()
    if a.make_prompts:
        make_prompts(Path(a.make_prompts))
    if a.score:
        score(Path(a.score), a.eval_id, torch.device("cuda"), a.which)


if __name__ == "__main__":
    main()
