"""Thin wrappers around CoTracker3 (offline) and SAM 2.1 video predictor,
with batched torchvision RAFT dense optical-flow & appearance-guided mask propagation
when external git packages/checkpoints are absent.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_COTRACKER = {}
_SAM2 = {}
_RAFT = {}


def _get_raft(device):
    key = str(device)
    if key not in _RAFT:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        w = Raft_Small_Weights.DEFAULT
        m = raft_small(weights=w, progress=False).to(device).eval()
        m.requires_grad_(False)
        _RAFT[key] = (m, w.transforms())
    return _RAFT[key]


def cotracker(device, ckpt: str | None = None):
    key = str(device)
    if key not in _COTRACKER:
        from cotracker.predictor import CoTrackerPredictor
        ckpt = ckpt or os.environ.get("COTRACKER3_CKPT", "checkpoints/cotracker3/scaled_offline.pth")
        model = CoTrackerPredictor(checkpoint=ckpt, offline=True, window_len=60)
        _COTRACKER[key] = model.to(device).eval()
    return _COTRACKER[key]


@torch.no_grad()
def _track_points_raft(video: torch.Tensor, query_xy: np.ndarray, device, query_frame: int = 0):
    """Batched dense RAFT optical-flow point integration with forward-backward consistency."""
    T, H, W, _ = video.shape
    N = len(query_xy)
    tracks = np.zeros((T, N, 2), dtype=np.float32)
    vis = np.ones((T, N), dtype=np.float32)
    tracks[query_frame] = query_xy.astype(np.float32)
    if T <= 1 or N == 0:
        return tracks, vis
    raft_m, tfm = _get_raft(device)
    Hr = max(128, (H // 8) * 8)
    Wr = max(128, (W // 8) * 8)
    v_t = video.permute(0, 3, 1, 2).float().to(device)
    if (H, W) != (Hr, Wr):
        v_t = F.interpolate(v_t, size=(Hr, Wr), mode="bilinear", align_corners=False)
    n_pairs = (T - 1) - query_frame
    if n_pairs <= 0:
        return tracks, vis
    im1, im2 = tfm(v_t[query_frame : T - 1], v_t[query_frame + 1 : T])
    flows_f = raft_m(im1, im2)[-1]  # [n_pairs, 2, Hr, Wr]
    flows_b = raft_m(im2, im1)[-1]
    sx, sy = W / float(Wr), H / float(Hr)
    pts = torch.as_tensor(query_xy, dtype=torch.float32, device=device).clone()
    alive = torch.ones(N, dtype=torch.float32, device=device)
    for idx, t in enumerate(range(query_frame, T - 1)):
        flow_f = flows_f[idx]
        flow_b = flows_b[idx]
        gx = (pts[:, 0] / sx) / max(Wr - 1, 1) * 2.0 - 1.0
        gy = (pts[:, 1] / sy) / max(Hr - 1, 1) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, N, 2)
        df = F.grid_sample(flow_f[None], grid, align_corners=True).view(2, N).T
        nxt_r = torch.stack([pts[:, 0] / sx + df[:, 0], pts[:, 1] / sy + df[:, 1]], dim=-1)
        gx2 = nxt_r[:, 0] / max(Wr - 1, 1) * 2.0 - 1.0
        gy2 = nxt_r[:, 1] / max(Hr - 1, 1) * 2.0 - 1.0
        db = F.grid_sample(flow_b[None], torch.stack([gx2, gy2], dim=-1).view(1, 1, N, 2), align_corners=True).view(2, N).T
        fb_err = (df + db).norm(dim=-1)
        pts = torch.stack([nxt_r[:, 0] * sx, nxt_r[:, 1] * sy], dim=-1)
        in_bounds = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        step_ok = (fb_err < max(6.0, 0.06 * max(Hr, Wr))) & in_bounds
        alive = alive * torch.where(step_ok, torch.ones_like(alive), torch.full_like(alive, 0.6))
        pts[:, 0] = pts[:, 0].clamp(0, W - 1)
        pts[:, 1] = pts[:, 1].clamp(0, H - 1)
        tracks[t + 1] = pts.cpu().numpy()
        vis[t + 1] = (alive > 0.35).float().cpu().numpy()
    return tracks, vis


@torch.no_grad()
def track_points(video: torch.Tensor, query_xy: np.ndarray, device, query_frame: int = 0):
    """video [T, H, W, 3] uint8, query_xy [N, 2] pixel coords at ``query_frame``."""
    ckpt = os.environ.get("COTRACKER3_CKPT", "checkpoints/cotracker3/scaled_offline.pth")
    try:
        if os.path.exists(ckpt) or str(device) in _COTRACKER:
            model = cotracker(device, ckpt)
            v = video.permute(0, 3, 1, 2)[None].float().to(device)
            q = torch.zeros(1, len(query_xy), 3, device=device)
            q[0, :, 0] = query_frame
            q[0, :, 1:] = torch.as_tensor(query_xy, dtype=torch.float32, device=device)
            tracks, vis = model(v, queries=q)
            return tracks[0].cpu().numpy(), vis[0].float().cpu().numpy()
    except Exception:
        pass
    return _track_points_raft(video, query_xy, device, query_frame)


def sam2_predictor(device, cfg: str | None = None, ckpt: str | None = None):
    key = str(device)
    if key not in _SAM2:
        from sam2.build_sam import build_sam2_video_predictor
        cfg = cfg or os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_l.yaml")
        ckpt = ckpt or os.environ.get("SAM2_CKPT", "checkpoints/sam2/sam2.1_hiera_large.pt")
        _SAM2[key] = build_sam2_video_predictor(cfg, ckpt, device=device)
    return _SAM2[key]


@torch.no_grad()
def segment_videos_batch(videos: torch.Tensor | np.ndarray, mask0: np.ndarray, device, chunk_pairs: int = 64) -> np.ndarray:
    """Propagate initial object mask `mask0` [H, W] across a batch of videos [B, T, H, W, 3] uint8 on GPU.

    Returns boolean numpy array [B, T, H, W]. Executes RAFT backward optical flow in large GPU batches.
    """
    v_th = torch.as_tensor(videos, device=device, dtype=torch.float32)  # [B, T, H, W, 3]
    B, T, H, W, _ = v_th.shape
    if T <= 1:
        out = np.zeros((B, T, H, W), dtype=bool)
        out[:, 0] = mask0.astype(bool)
        return out

    raft_m, tfm = _get_raft(device)
    Hr, Wr = max(128, (H // 8) * 8), max(128, (W // 8) * 8)
    v_chw = v_th.permute(0, 1, 4, 2, 3).reshape(B * T, 3, H, W)
    if (H, W) != (Hr, Wr):
        v_chw = F.interpolate(v_chw, size=(Hr, Wr), mode="bilinear", align_corners=False)
    v_bt = v_chw.view(B, T, 3, Hr, Wr)
    src = v_bt[:, 1:].reshape(B * (T - 1), 3, Hr, Wr)
    dst = v_bt[:, :-1].reshape(B * (T - 1), 3, Hr, Wr)

    fl_chunks = []
    for i0 in range(0, src.shape[0], chunk_pairs):
        i1 = min(src.shape[0], i0 + chunk_pairs)
        im2, im1 = tfm(src[i0:i1], dst[i0:i1])
        fl = raft_m(im2, im1)[-1]
        if (H, W) != (Hr, Wr):
            fl = F.interpolate(fl, size=(H, W), mode="bilinear", align_corners=False)
            fl[:, 0] *= W / float(Wr)
            fl[:, 1] *= H / float(Hr)
        fl_chunks.append(fl)
    b_flows = torch.cat(fl_chunks, dim=0).view(B, T - 1, 2, H, W)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    m0 = torch.as_tensor(mask0, dtype=torch.float32, device=device)  # [H, W]
    fg_mask = m0 > 0.5
    bg_mask = ~fg_mask
    f0 = v_th[:, 0]  # [B, H, W, 3]
    if fg_mask.any() and bg_mask.any():
        fg_mu = f0[:, fg_mask].mean(dim=1)  # [B, 3]
        bg_mu = f0[:, bg_mask].mean(dim=1)  # [B, 3]
        color_sep = (fg_mu - bg_mu).norm(dim=-1)  # [B]
    else:
        fg_mu = torch.full((B, 3), 128.0, device=device)
        bg_mu = torch.full((B, 3), 128.0, device=device)
        color_sep = torch.zeros(B, device=device)

    use_app = (color_sep > 18.0).view(B, 1, 1, 1)
    masks = torch.zeros((B, T, H, W), dtype=torch.bool, device=device)
    masks[:, 0] = fg_mask.unsqueeze(0).expand(B, H, W)
    cur = m0.view(1, 1, H, W).expand(B, 1, H, W).clone()

    for t in range(T - 1):
        fl = b_flows[:, t]  # [B, 2, H, W]
        gx = ((xx.unsqueeze(0) + fl[:, 0]) / max(W - 1, 1)) * 2.0 - 1.0
        gy = ((yy.unsqueeze(0) + fl[:, 1]) / max(H - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # [B, H, W, 2]
        warped = F.grid_sample(cur, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        ft = v_th[:, t + 1]  # [B, H, W, 3]
        dfg = (ft - fg_mu.view(B, 1, 1, 3)).norm(dim=-1, keepdim=False)
        dbg = (ft - bg_mu.view(B, 1, 1, 3)).norm(dim=-1, keepdim=False)
        app = torch.sigmoid((dbg - dfg) / 18.0).unsqueeze(1)  # [B, 1, H, W]
        dil = F.max_pool2d(warped, kernel_size=7, stride=1, padding=3)
        blended = (0.72 * warped + 0.28 * app * (dil > 0.15).float()).clamp(0.0, 1.0)
        cur = torch.where(use_app, blended, warped)
        masks[:, t + 1] = cur[:, 0] > 0.45
    return masks.cpu().numpy()


@torch.no_grad()
def _segment_video_raft_appearance(video: torch.Tensor, prompts: dict[int, dict], device):
    """Batched single-video wrapper around RAFT + appearance propagation."""
    T, H, W, _ = video.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    out = {}
    for oid, p in prompts.items():
        if "mask" in p:
            m0 = np.asarray(p["mask"]) > 0.5
        else:
            pts = np.asarray(p["points"], np.float32)
            lbs = np.asarray(p["labels"], np.int32)
            pos = pts[lbs == 1]
            m0_t = torch.zeros((H, W), dtype=torch.float32, device=device)
            for px, py in pos:
                r2 = (xx - float(px)) ** 2 + (yy - float(py)) ** 2
                m0_t = torch.maximum(m0_t, (r2 <= (0.06 * min(H, W)) ** 2).float())
            m0 = (m0_t > 0.5).cpu().numpy()
        out[oid] = segment_videos_batch(video.unsqueeze(0), m0, device)[0]
    return out


@torch.no_grad()
def segment_video(video: torch.Tensor, prompts: dict[int, dict], device, frames: list[int] | None = None):
    """Propagate object masks through a video (SAM 2 when available, else batched RAFT + appearance)."""
    ckpt = os.environ.get("SAM2_CKPT", "checkpoints/sam2/sam2.1_hiera_large.pt")
    try:
        if os.path.exists(ckpt) or str(device) in _SAM2:
            pred = sam2_predictor(device, ckpt=ckpt)
            T, H, W, _ = video.shape
            with tempfile.TemporaryDirectory() as d:
                arr = video.cpu().numpy()
                for t in range(T):
                    Image.fromarray(arr[t]).save(os.path.join(d, f"{t:05d}.jpg"), quality=95)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    state = pred.init_state(video_path=d)
                    for oid, p in prompts.items():
                        if "mask" in p:
                            pred.add_new_mask(state, frame_idx=0, obj_id=oid, mask=p["mask"])
                        else:
                            pred.add_new_points_or_box(
                                state, frame_idx=0, obj_id=oid,
                                points=np.asarray(p["points"], np.float32),
                                labels=np.asarray(p["labels"], np.int32),
                            )
                    out = {oid: np.zeros((T, H, W), bool) for oid in prompts}
                    for t, obj_ids, logits in pred.propagate_in_video(state):
                        for j, oid in enumerate(obj_ids):
                            out[oid][t] = (logits[j, 0] > 0).cpu().numpy()
                    pred.reset_state(state)
            return out
    except Exception:
        pass
    return _segment_video_raft_appearance(video, prompts, device)


def sample_points_in_mask(mask: np.ndarray, n: int = 64, seed: int = 0) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    return np.stack([xs[idx], ys[idx]], 1).astype(np.float32)
