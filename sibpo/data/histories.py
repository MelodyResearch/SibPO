"""History records, video I/O and the training-mixture sampler.

Every prepared dataset is a JSONL manifest of :class:`History` records produced
by ``scripts/04_prepare_histories.py``.  One record = one history h with ONE
recorded future y (the paper's setting).  Paths are relative to ``DATA_ROOT``.

Mixture rules (Appendix B):
* five mechanism families: falling (PISA), physion (8 contact scenarios),
  throw / bounce / collide (our Kubric, 4,000 histories each);
* splits by source scene; 10% of training scenes held out for validation;
* each run draws 150 x P = 600 histories and uses each at most once;
* held-out runs drop the falling family, or one Physion scenario (all-but-one).
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

PHYSION_SCENARIOS = ["dominoes", "support", "collide", "contain", "drop", "link", "roll", "drape"]
FAMILIES = ["falling", "physion", "throw", "bounce", "collide"]


@dataclass
class History:
    hid: str
    family: str                    # falling | physion | throw | bounce | collide
    scenario: str                  # Physion scenario / Kubric family / PISA object class
    source_scene: str              # split key
    split: str                     # train | val | test
    prompt: str
    frames_path: str               # npz: frames uint8 [Tfull, H, W, 3] (history + recorded future)
    num_history_frames: int        # frames [0, num_history_frames) are the history
    fps: float
    num_cond_latent_frames: int = 1
    meta: dict = field(default_factory=dict)   # masks, throw_dir_xy, record_cell, record_raw, ...

    @staticmethod
    def from_dict(d: dict) -> "History":
        return History(**{k: d[k] for k in History.__dataclass_fields__ if k in d})

    def to_dict(self):
        return asdict(self)


def data_root() -> Path:
    return Path(os.environ.get("SIBPO_DATA", "data"))


def resolve(p: str) -> str:
    return p if os.path.isabs(p) else str(data_root() / p)


def load_manifest(path) -> list[History]:
    with open(resolve(str(path))) as f:
        return [History.from_dict(json.loads(l)) for l in f if l.strip()]


def write_manifest(path, histories: list[History]):
    path = Path(resolve(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for h in histories:
            f.write(json.dumps(h.to_dict()) + "\n")


# ---------------------------------------------------------------------------
# video I/O
# ---------------------------------------------------------------------------
def _resize_crop(frames: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """frames [T, 3, h, w] float -> center-crop to H:W aspect, bilinear resize."""
    _, _, h, w = frames.shape
    y0, y1, x0, x1 = crop_box(h, w, H, W)
    frames = frames[..., y0:y1, x0:x1]
    return torch.nn.functional.interpolate(frames, size=(H, W), mode="bilinear", align_corners=False, antialias=True)


def crop_box(h: int, w: int, H: int, W: int):
    """Center crop (y0, y1, x0, x1) of an h x w image to the H:W aspect used by ``_resize_crop``."""
    target = W / H
    if w / h > target:
        nw = int(round(h * target))
        x0 = (w - nw) // 2
        return 0, h, x0, x0 + nw
    nh = int(round(w / target))
    y0 = (h - nh) // 2
    return y0, y0 + nh, 0, w


def resize_crop_mask(mask: np.ndarray, H: int, W: int) -> np.ndarray:
    """Masks follow exactly the same crop + resize as the frames (nearest neighbour)."""
    mask = np.asarray(mask)
    if mask.shape[-2:] == (H, W):
        return mask.astype(bool)
    y0, y1, x0, x1 = crop_box(mask.shape[-2], mask.shape[-1], H, W)
    t = torch.from_numpy(mask[..., y0:y1, x0:x1].astype(np.float32))
    lead = t.shape[:-2]
    t = t.reshape(-1, 1, *t.shape[-2:])
    t = torch.nn.functional.interpolate(t, size=(H, W), mode="nearest")
    return (t.reshape(*lead, H, W) > 0.5).numpy()


def load_frames(h: History) -> np.ndarray:
    z = np.load(resolve(h.frames_path))
    return z["frames"]


def resample_indices(n_src: int, src_fps: float, dst_fps: float, n_dst: int, start: int = 0) -> list[int]:
    idx = [start + int(round(k * src_fps / dst_fps)) for k in range(n_dst)]
    return [min(i, n_src - 1) for i in idx]


def history_tensor(h: History, H: int, W: int, n_cond_pixel_frames: int, model_fps: float) -> torch.Tensor:
    """[Tc, 3, H, W] in [-1, 1]: the last Tc history frames resampled to the model fps."""
    fr = load_frames(h)
    last = h.num_history_frames - 1
    step = h.fps / model_fps
    idx = [max(0, int(round(last - (n_cond_pixel_frames - 1 - k) * step))) for k in range(n_cond_pixel_frames)]
    x = torch.from_numpy(fr[idx]).permute(0, 3, 1, 2).float() / 127.5 - 1
    return _resize_crop(x, H, W)


def record_tensor(h: History, H: int, W: int, num_frames: int, model_fps: float) -> torch.Tensor:
    """[T, 3, H, W] in [-1, 1]: the recorded future starting at the last history frame."""
    fr = load_frames(h)
    idx = resample_indices(len(fr), h.fps, model_fps, num_frames, start=h.num_history_frames - 1)
    x = torch.from_numpy(fr[idx]).permute(0, 3, 1, 2).float() / 127.5 - 1
    return _resize_crop(x, H, W)


def to_uint8_video(x: torch.Tensor) -> torch.Tensor:
    """[T, 3, H, W] in [-1, 1] -> [T, H, W, 3] uint8."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# training mixture
# ---------------------------------------------------------------------------
def build_mixture(manifests: dict[str, str], exclude_families=(), exclude_scenarios=(), split="train") -> list[History]:
    pool = []
    for fam, path in manifests.items():
        if fam in exclude_families:
            continue
        for h in load_manifest(path):
            if h.split == split and h.scenario not in exclude_scenarios:
                pool.append(h)
    return pool


class OnceSampler:
    """Draw ``num_updates * P`` distinct histories; rank r takes P/world of each update."""

    def __init__(self, pool: list[History], num_updates: int, P: int, seed: int, rank: int = 0, world: int = 1,
                 balance_families: bool = True):
        assert P % world == 0, "P must be divisible by the number of ranks (one group never spans GPUs)"
        rng = random.Random(seed)
        need = num_updates * P
        if balance_families:
            by = {}
            for h in pool:
                by.setdefault(h.family, []).append(h)
            for v in by.values():
                rng.shuffle(v)
            order, fams = [], sorted(by)
            while len(order) < need and any(by.values()):
                for f in fams:
                    if by[f]:
                        order.append(by[f].pop())
            chosen = order[:need]
            rng.shuffle(chosen)
        else:
            chosen = rng.sample(pool, need)
        if len(chosen) < need:
            raise ValueError(f"pool has {len(pool)} histories, need {need}")
        self.updates = [chosen[u * P:(u + 1) * P] for u in range(num_updates)]
        self.local = P // world
        self.rank = rank

    def __len__(self):
        return len(self.updates)

    def batch(self, update: int) -> list[History]:
        return self.updates[update][self.rank * self.local:(self.rank + 1) * self.local]
