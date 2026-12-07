"""Pure-numpy kinematics on point tracks: ground contact, bounces, exit direction.

Separated from the trackers so it can be unit-tested and reused for the
recorded videos (where Kubric gives exact masks) and generated videos.
"""
from __future__ import annotations

import numpy as np


def bottom_curve(tracks: np.ndarray, vis: np.ndarray, min_visible: float = 0.5, q: float = 0.9):
    """Per-frame bottom of the tracked object (high quantile of visible y) and centroid x.

    tracks [T, N, 2] (x, y), vis [T, N].  Returns (bottom_y [T], center_x [T], ok [T]).
    """
    T = tracks.shape[0]
    by, cx, ok = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T, bool)
    for t in range(T):
        m = vis[t] > 0.5
        if m.mean() < min_visible * 0.5 or m.sum() < 3:
            continue
        by[t] = np.quantile(tracks[t, m, 1], q)
        cx[t] = np.median(tracks[t, m, 0])
        ok[t] = True
    return by, cx, ok


def ground_row_from_mask(ground_mask: np.ndarray, x: float) -> float:
    """Top image row of the ground region at column x (the 'ground line')."""
    H, W = ground_mask.shape
    xi = int(np.clip(round(x), 0, W - 1))
    cols = ground_mask[:, max(0, xi - 2): xi + 3].any(1)
    rows = np.nonzero(cols)[0]
    return float(rows.min()) if len(rows) else float("inf")


def first_contact_frame(bottom_y: np.ndarray, ok: np.ndarray, ground_y: float | np.ndarray,
                        speed_tol: float = 0.75, settle: int = 2, min_drop_px: float = 3.0):
    """First frame where the falling object stops its downward motion at/below the ground line.

    Returns (frame or None if not landed, readable flag).
    """
    T = len(bottom_y)
    if ok.mean() < 0.5 or not ok[0]:
        return None, False
    y = bottom_y.copy()
    # fill short gaps
    idx = np.arange(T)
    good = ok & np.isfinite(y)
    y = np.interp(idx, idx[good], y[good])
    gy = np.broadcast_to(np.asarray(ground_y, float), (T,))
    v = np.diff(y, prepend=y[0])
    fell = y - y[0] > min_drop_px
    for t in range(1, T):
        # the ground line only gates contact when it was found in the first frame
        if np.isfinite(gy[t]):
            below = y[t] >= gy[t] - max(2.0, 0.04 * max(gy[t] - y[0], 1.0))
        else:
            below = True
        nxt = [v[min(t + s, T - 1)] for s in range(1, settle + 1)]
        stop = all(n <= speed_tol for n in nxt) or (t + 1 < T and v[t + 1] < -speed_tol)
        if fell[t] and below and v[t] > 0 and stop:
            return t, True
    return None, True  # readable but still falling at the last frame


def count_bounces(bottom_y: np.ndarray, ok: np.ndarray, contact: int | None, min_hop_px: float = 4.0):
    """Number of bounces after first contact: rises of the bottom by more than min_hop_px."""
    if contact is None:
        return 0
    idx = np.arange(len(bottom_y))
    good = ok & np.isfinite(bottom_y)
    if good.sum() < 3:
        return 0
    y = np.interp(idx, idx[good], bottom_y[good])[contact:]
    n, ground, airborne = 0, y[0], False
    for val in y[1:]:
        if not airborne and ground - val > min_hop_px:
            airborne = True
        elif airborne and val >= ground - 0.5 * min_hop_px:
            n += 1
            airborne = False
        ground = max(ground, val) if not airborne else ground
    return n


def projected_displacement(center_x: np.ndarray, bottom_y: np.ndarray, t: int, direction_xy) -> float:
    d = np.asarray(direction_xy, float)
    d = d / (np.linalg.norm(d) + 1e-9)
    return float((center_x[t] - center_x[0]) * d[0] + (bottom_y[t] - bottom_y[0]) * d[1])


def exit_angle(xy: np.ndarray, t0: int, horizon: int = 4) -> float | None:
    """Direction (radians, image coords) of motion from frame t0 over ``horizon`` frames."""
    t1 = min(t0 + horizon, len(xy) - 1)
    if t1 <= t0 or not np.all(np.isfinite(xy[[t0, t1]])):
        return None
    dx, dy = xy[t1] - xy[t0]
    if np.hypot(dx, dy) < 1.0:
        return None
    return float(np.arctan2(dy, dx))
