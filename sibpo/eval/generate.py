"""Batched generation for every benchmark, written to disk once and re-used by all judges.

Deployment settings (Table S9 / Appendix C):
  sampler      : 'sde' (training sampler, default) | 'ode'
  guidance_mult: w = guidance_mult * w0   ({0.5, 0.75, 1, 1.5}; 'w=1' -> pass guidance_abs=1)
  noise_mult   : sampler noise multiplier (spread-matched controls search {1, 1.2, ..., 2})
  shared_init  : tie x_T within the replay group (Table S7 / Gamma_u)

Videos are saved as uint8 npz (exact pixels for the readouts) and optionally mp4 for
benchmarks whose official evaluators read video files.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..models.base import HistoryBatch
from ..models.registry import build_world_model


@dataclass
class DeploySetting:
    sampler: str = "sde"
    guidance_mult: float = 1.0
    guidance_abs: float | None = None
    noise_mult: float = 1.0

    @property
    def tag(self) -> str:
        g = f"w{self.guidance_abs:g}" if self.guidance_abs is not None else f"gm{self.guidance_mult:g}"
        return f"{self.sampler}_{g}_nm{self.noise_mult:g}"


def load_eval_model(model_cfg: dict, lora_path: str | None, device, height=None, width=None, num_frames=None):
    cfg = dict(model_cfg)
    if height:
        cfg["height"] = height
    if width:
        cfg["width"] = width
    if num_frames:
        cfg["num_frames"] = num_frames
    cfg["gradient_checkpointing"] = False
    wm = build_world_model(cfg, device, lora=lora_path is not None, lora_path=lora_path)
    wm.transformer.eval()
    return wm


@torch.no_grad()
def generate_videos(wm, frames: torch.Tensor, prompt: str, hid: str, n: int, seed, setting: DeploySetting,
                    num_cond_latent_frames: int = 1, shared_init: bool = False, batch: int = 8) -> np.ndarray:
    """frames [Tc, 3, H, W] in [-1, 1] -> uint8 [n, T, H, W, 3]."""
    w0 = wm.guidance_scale
    w = setting.guidance_abs if setting.guidance_abs is not None else w0 * setting.guidance_mult
    out = []
    for s in range(0, n, batch):
        k = min(batch, n - s)
        hb = HistoryBatch([hid], frames[None], [prompt], num_cond_latent_frames)
        vids = wm.generate(hb, k, seed=f"{seed}|{s}", deterministic=(setting.sampler == "ode"),
                           noise_mult=setting.noise_mult, guidance_scale=w, shared_init=shared_init)
        out.append(vids.numpy())
    return np.concatenate(out)


def save_videos(path: Path, videos: np.ndarray, fps: float, mp4: bool = False, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), videos=videos)
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta))
    if mp4:
        import imageio.v3 as iio
        for i, v in enumerate(videos):
            iio.imwrite(path.parent / f"{path.stem}_{i:03d}.mp4", v, fps=fps, codec="libx264", quality=9)


def load_videos(path: Path) -> np.ndarray:
    return np.load(Path(path).with_suffix(".npz"))["videos"]
