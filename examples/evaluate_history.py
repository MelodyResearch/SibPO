"""Reload a trained adapter, generate siblings for one validation history and score its cells."""
import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from sibpo.config import to_dict
from sibpo.data.histories import build_mixture, history_tensor
from sibpo.eval.generate import DeploySetting, generate_videos, load_eval_model
from sibpo.eval.stats import energy_score_cells
from sibpo.readouts.video_readouts import build_readout
from sibpo.train.common import seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--base", action="store_true", help="evaluate the base model without the adapter")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.run / "config.yaml")
    seed_everything(int(cfg.train.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm = load_eval_model(to_dict(cfg.model), None if args.base else str(args.run / "final.pt"), device)
    val = build_mixture(to_dict(cfg.data.manifests), cfg.data.exclude_families, cfg.data.exclude_scenarios, split="val")
    h = val[0]
    frames = history_tensor(h, wm.height, wm.width, 4 * (h.num_cond_latent_frames - 1) + 1,
                            h.meta.get("play_fps", wm.fps))
    videos = generate_videos(wm, frames, h.prompt, h.hid, 4, 0, DeploySetting(),
                             num_cond_latent_frames=h.num_cond_latent_frames, batch=1)
    readout = build_readout(h.family, device, to_dict(cfg.readout))
    cells = readout(torch.from_numpy(videos), [h.meta] * len(videos)).cells.cpu().numpy()
    print("shape", videos.shape, "cells", cells.tolist(), "record", h.meta["record_cell"],
          "energy", energy_score_cells(cells, int(h.meta["record_cell"])))


if __name__ == "__main__":
    main()
