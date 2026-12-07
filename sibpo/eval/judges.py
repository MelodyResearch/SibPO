"""Evaluation judges (always different from the training readouts, Appendix B).

* PISA mask pipeline: SAM 2 masks of the dropping object prompted on the first frame;
  the landing frame is the first contact of the MASK bottom with the ground line.
  (Training uses CoTracker3 point tracks instead.)
* Kubric evaluation readout: SAM 2 mask of the object intersected with the ground plane.
"""
from __future__ import annotations

import numpy as np
import torch

from ..readouts import kinematics as K
from ..readouts.trackers import segment_video


def mask_bottom_curve(masks: np.ndarray):
    """masks [T, H, W] bool -> (bottom_y, center_x, ok) per frame."""
    T = masks.shape[0]
    by, cx, ok = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T, bool)
    for t in range(T):
        ys, xs = np.nonzero(masks[t])
        if len(ys) < 6:
            continue
        by[t] = np.quantile(ys, 0.98)
        cx[t] = np.median(xs)
        ok[t] = True
    return by, cx, ok


def pisa_object_masks(video: torch.Tensor, obj_mask0: np.ndarray, device) -> np.ndarray:
    """SAM 2 masks [T, H, W] of the dropping object, prompted with its first-frame mask."""
    return segment_video(video, {1: {"mask": obj_mask0}}, device)[1]


def landing_from_masks(masks: np.ndarray, ground_mask0: np.ndarray | None):
    by, cx, ok = mask_bottom_curve(masks)
    gy = K.ground_row_from_mask(ground_mask0, np.nanmedian(cx)) if ground_mask0 is not None else np.inf
    t, readable = K.first_contact_frame(by, ok, gy)
    if not readable:
        return None
    return len(masks) if t is None else t


def pisa_landing_frame(video: torch.Tensor, obj_mask0: np.ndarray, ground_mask0: np.ndarray | None, device):
    """Returns landing frame (int), len(video) if still falling, or None if unreadable."""
    return landing_from_masks(pisa_object_masks(video, obj_mask0, device), ground_mask0)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Mean per-frame IoU of two binary mask sequences (frames with an empty union are skipped)."""
    T = min(len(a), len(b))
    vals = []
    for t in range(T):
        u = np.logical_or(a[t], b[t]).sum()
        if u:
            vals.append(np.logical_and(a[t], b[t]).sum() / u)
    return float(np.mean(vals)) if vals else 0.0


def kubric_eval_outcome(family: str, video, meta: dict, device, edges):
    """SAM 2 + ground-plane readout for the Kubric distributional split -> outcome cell or None."""
    from ..readouts.binning import to_cell, to_circular_cell

    from ..data.histories import resize_crop_mask

    Hv, Wv = video.shape[1:3]
    obj0 = resize_crop_mask(np.load(meta["object_mask0"])["mask"], Hv, Wv)
    ground0 = resize_crop_mask(np.load(meta["ground_mask0"])["mask"], Hv, Wv) if meta.get("ground_mask0") else None
    prompts = {1: {"mask": obj0}}
    if family == "collide":
        prompts[2] = {"mask": resize_crop_mask(np.load(meta["target_mask0"])["mask"], Hv, Wv)}
    masks = segment_video(video, prompts, device)
    by, cx, ok = mask_bottom_curve(masks[1])
    gy = K.ground_row_from_mask(ground0, np.nanmedian(cx)) if ground0 is not None else np.inf
    t, readable = K.first_contact_frame(by, ok, gy)
    if not readable:
        return None
    W = video.shape[2]
    if family == "throw":
        if t is None:
            return None
        return to_cell(K.projected_displacement(cx, by, t, meta["throw_dir_xy"]) / W, edges["throw"])
    if family == "bounce":
        from ..readouts.video_readouts import BOUNCE_CAP
        return min(K.count_bounces(by, ok, t, min_hop_px=max(2.0, 0.01 * video.shape[1])), BOUNCE_CAP)
    if family == "collide":
        tby, tcx, _ = mask_bottom_curve(masks[2])
        ct = np.stack([tcx, tby], 1)
        moved = np.linalg.norm(ct - ct[0], axis=1) > 3.0
        if not np.any(moved & np.isfinite(ct).all(1)):
            return None
        t0 = int(np.argmax(moved))
        ang = K.exit_angle(np.stack([cx, by], 1), t0)
        return None if ang is None else to_circular_cell(ang, edges["collide"])
    raise ValueError(family)
