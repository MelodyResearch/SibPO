"""The four training readouts of Appendix B.

=============  ==========================================================  =========
family         outcome cell                                                cells
=============  ==========================================================  =========
falling        frame of first ground contact (0..T-1), T = still falling     T + 2
throw          landing position along the throw direction, octile cell       8 + 1
bounce         number of bounces before rest, 0..8 (8 = eight or more)      9 + 1
collide        exit direction of the projectile after contact, octiles      8 + 1
physion        SAM 2 masks of the two queried objects adjacent in last frame 2 + 1
=============  ==========================================================  =========
(+1 = unreadable).  CoTracker3 tracks points sampled inside the object mask of
the history frame; the ground line is the top of the ground region in the first
frame (from the simulator's floor mask for Kubric/PISA histories, SAM 2 otherwise).
"""
from __future__ import annotations

BOUNCE_CAP = 8   # bounce cells 0..8, the last one holding eight or more bounces

from functools import lru_cache

import numpy as np
import torch

from . import kinematics as K
from .base import OrdinalCellsMixin, Readout, ReadoutResult
from .binning import load_edges, to_cell, to_circular_cell


@lru_cache(maxsize=4096)
def _load_mask(path: str) -> np.ndarray:
    z = np.load(path)
    return (z["mask"] if "mask" in z.files else z[z.files[0]]).astype(bool)


def _resize_mask(mask: np.ndarray, H: int, W: int) -> np.ndarray:
    from ..data.histories import resize_crop_mask
    return resize_crop_mask(mask, H, W)


class _TrackedReadout(Readout):
    def __init__(self, device, n_points: int = 64):
        self.device = device
        self.n_points = n_points

    def _track(self, video, mask0, seed=0):
        from .trackers import sample_points_in_mask, track_points

        q = sample_points_in_mask(mask0, self.n_points, seed)
        if len(q) < 3:
            return None
        return track_points(video, q, self.device)

    def _masks(self, meta, H, W, key="object_mask0"):
        obj = _resize_mask(_load_mask(meta[key]), H, W)
        ground = _resize_mask(_load_mask(meta["ground_mask0"]), H, W) if meta.get("ground_mask0") else None
        return obj, ground


class FallingReadout(OrdinalCellsMixin, _TrackedReadout):
    name = "falling_landing_frame"

    def __init__(self, device, num_frames: int = 25, **kw):
        super().__init__(device, **kw)
        self.T = num_frames
        self.num_cells = num_frames + 2
        self.n_ordered = num_frames + 1

    def measure(self, video: torch.Tensor, meta: dict):
        T, H, W, _ = video.shape
        obj, ground = self._masks(meta, H, W)
        tr = self._track(video, obj)
        if tr is None:
            return None, False
        by, cx, ok = K.bottom_curve(*tr)
        gy = K.ground_row_from_mask(ground, np.nanmedian(cx)) if ground is not None else np.inf
        return K.first_contact_frame(by, ok, gy)

    def __call__(self, videos, metas):
        cells, raw = [], []
        for v, m in zip(videos, metas):
            frame, readable = self.measure(v, m)
            if not readable:
                cells.append(self.unreadable_cell)
            else:
                cells.append(self.T if frame is None else min(frame, self.T - 1))
            raw.append(frame)
        return ReadoutResult(torch.tensor(cells), raw)


class ThrowReadout(OrdinalCellsMixin, _TrackedReadout):
    name = "throw_landing_position"
    num_cells = 9
    n_ordered = 8

    def __init__(self, device, edges_path: str, **kw):
        super().__init__(device, **kw)
        self.edges = load_edges(edges_path)

    def measure(self, video, meta):
        T, H, W, _ = video.shape
        obj, ground = self._masks(meta, H, W)
        tr = self._track(video, obj)
        if tr is None:
            return None
        by, cx, ok = K.bottom_curve(*tr)
        gy = K.ground_row_from_mask(ground, np.nanmedian(cx)) if ground is not None else np.inf
        t, readable = K.first_contact_frame(by, ok, gy)
        if not readable or t is None:
            return None
        return K.projected_displacement(cx, by, t, meta["throw_dir_xy"]) / W  # normalised by width

    def __call__(self, videos, metas):
        raw = [self.measure(v, m) for v, m in zip(videos, metas)]
        cells = [self.unreadable_cell if r is None else to_cell(r, self.edges) for r in raw]
        return ReadoutResult(torch.tensor(cells), raw)


class BounceReadout(OrdinalCellsMixin, _TrackedReadout):
    name = "bounce_count"
    num_cells = 10
    n_ordered = 9

    def measure(self, video, meta):
        T, H, W, _ = video.shape
        obj, ground = self._masks(meta, H, W)
        tr = self._track(video, obj)
        if tr is None:
            return None
        by, cx, ok = K.bottom_curve(*tr)
        gy = K.ground_row_from_mask(ground, np.nanmedian(cx)) if ground is not None else np.inf
        t, readable = K.first_contact_frame(by, ok, gy)
        if not readable:
            return None
        return K.count_bounces(by, ok, t, min_hop_px=max(2.0, 0.01 * H))

    def __call__(self, videos, metas):
        raw = [self.measure(v, m) for v, m in zip(videos, metas)]
        cells = [self.unreadable_cell if r is None else min(int(r), BOUNCE_CAP) for r in raw]
        return ReadoutResult(torch.tensor(cells), raw)


class CollideReadout(OrdinalCellsMixin, _TrackedReadout):
    name = "collision_exit_direction"
    num_cells = 9
    n_ordered = 8
    circular = True

    def __init__(self, device, edges_path: str, contact_px: float = 3.0, **kw):
        super().__init__(device, **kw)
        self.spec = load_edges(edges_path)
        self.contact_px = contact_px

    def measure(self, video, meta):
        T, H, W, _ = video.shape
        proj = _resize_mask(_load_mask(meta["object_mask0"]), H, W)
        targ = _resize_mask(_load_mask(meta["target_mask0"]), H, W)
        tp, tt = self._track(video, proj, 0), self._track(video, targ, 1)
        if tp is None or tt is None:
            return None
        cp = np.array([np.median(tp[0][t][tp[1][t] > 0.5], 0) if (tp[1][t] > 0.5).sum() > 2 else [np.nan] * 2 for t in range(T)])
        ct = np.array([np.median(tt[0][t][tt[1][t] > 0.5], 0) if (tt[1][t] > 0.5).sum() > 2 else [np.nan] * 2 for t in range(T)])
        # contact: the target starts moving (> contact_px from its initial position)
        moved = np.linalg.norm(ct - ct[0], axis=1) > self.contact_px
        if not np.any(moved & np.isfinite(ct).all(1)):
            return None
        t0 = int(np.argmax(moved))
        return K.exit_angle(cp, t0)

    def __call__(self, videos, metas):
        raw = [self.measure(v, m) for v, m in zip(videos, metas)]
        cells = [self.unreadable_cell if r is None else to_circular_cell(r, self.spec) for r in raw]
        return ReadoutResult(torch.tensor(cells), raw)


class PhysionContactReadout(Readout):
    """SAM 2 masks of the agent (red) and patient (yellow) in the last frame.

    contact = the dilated agent mask touches the patient mask; a separate cell
    holds videos in which either object is lost (Appendix B).
    """

    name = "physion_contact"
    num_cells = 3

    def __init__(self, device, dilate_px: int = 3, min_area_px: int = 12):
        self.device, self.dilate_px, self.min_area = device, dilate_px, min_area_px

    def measure(self, video, meta):
        from .trackers import segment_video

        T, H, W, _ = video.shape
        prompts = {1: {"mask": _resize_mask(_load_mask(meta["agent_mask0"]), H, W)},
                   2: {"mask": _resize_mask(_load_mask(meta["patient_mask0"]), H, W)}}
        masks = segment_video(video, prompts, self.device)
        a, p = masks[1][-1], masks[2][-1]
        if a.sum() < self.min_area or p.sum() < self.min_area:
            return None
        k = 2 * self.dilate_px + 1
        a_d = torch.nn.functional.max_pool2d(torch.from_numpy(a.astype(np.float32))[None, None], k, 1, self.dilate_px)[0, 0].numpy() > 0
        return bool((a_d & p).any())

    def __call__(self, videos, metas):
        raw = [self.measure(v, m) for v, m in zip(videos, metas)]
        cells = [2 if r is None else int(r) for r in raw]
        return ReadoutResult(torch.tensor(cells), raw)


class SyntheticReadout(OrdinalCellsMixin, Readout):
    """Test-only readout: mean brightness of the last frame in 4 ordered cells."""

    name = "synthetic_brightness"
    num_cells = 5
    n_ordered = 4

    def __call__(self, videos, metas):
        b = torch.stack([v[-1].float().mean() / 255.0 for v in videos])
        cells = torch.clamp((b * 4).long(), 0, 3)
        return ReadoutResult(cells, b.tolist())


def build_readout(family: str, device, cfg: dict) -> Readout:
    if family == "synthetic":
        return SyntheticReadout()
    if family == "falling":
        return FallingReadout(device, num_frames=cfg.get("num_frames", 25))
    if family == "throw":
        return ThrowReadout(device, cfg["edges"]["throw"])
    if family == "bounce":
        return BounceReadout(device)
    if family == "collide":
        return CollideReadout(device, cfg["edges"]["collide"])
    if family == "physion":
        return PhysionContactReadout(device)
    raise ValueError(family)
