"""Write a tiny synthetic dataset (manifest + npz clips) for the CPU end-to-end tests."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from sibpo.data.histories import History, write_manifest
from sibpo.readouts.video_readouts import SyntheticReadout


def main(root: str, n: int = 40, T: int = 12, H: int = 64, W: int = 64):
    os.environ["SIBPO_DATA"] = root
    rng = np.random.default_rng(0)
    hs, ro = [], SyntheticReadout()
    for i in range(n):
        base = rng.integers(0, 255, size=(1, H, W, 3), dtype=np.uint8)
        drift = rng.uniform(-80, 80)
        frames = np.clip(base.astype(float) + np.linspace(0, drift, T)[:, None, None, None], 0, 255).astype(np.uint8)
        p = Path(root) / "clips" / f"syn_{i:04d}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, frames=frames)
        cell = int(ro(torch.from_numpy(frames)[None], [{}]).cells[0])
        hs.append(History(hid=f"syn_{i:04d}", family="synthetic", scenario="synthetic", source_scene=f"s{i // 2}",
                          split="train" if i < n - 8 else "val", prompt="A synthetic object moves.",
                          frames_path=str(p), num_history_frames=1, fps=16.0,
                          meta={"record_cell": cell}))
    write_manifest(Path(root) / "manifests" / "synthetic.jsonl", hs)
    print(f"wrote {n} histories to {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/sibpo_tiny/data")
    main(ap.parse_args().root)
