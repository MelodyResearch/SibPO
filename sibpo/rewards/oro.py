"""PISA Object Reward Optimization (ORO) losses, differentiable through the decoder."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

_M = {}


def _pisa_root():
    return os.environ.get("PISA_ROOT", "third_party/pisa-experiments")


def sam2_video_predictor_differentiable(device):
    if "sam2" not in _M:
        pisa_sam = os.path.join(_pisa_root(), "sam2")
        if os.path.isdir(pisa_sam):
            sys.path.insert(0, pisa_sam)
            from sam2.build_sam import build_sam2_video_predictor
            _M["sam2"] = build_sam2_video_predictor(
                "configs/sam2.1/sam2.1_hiera_l.yaml",
                os.environ.get("SAM2_CKPT", "checkpoints/sam2/sam2.1_hiera_large.pt"),
                device=device,
            )
        else:
            _M["sam2"] = None
    return _M["sam2"]


def _soft_prototype_seg_masks(video: torch.Tensor, gt_masks: torch.Tensor) -> torch.Tensor:
    """Differentiable colour/spatial prototype mask tracker when PISA SAM2 fork is absent."""
    # video: [T, 3, H, W], gt_masks: [T, N, H, W]
    T, N, H, W = gt_masks.shape
    v0 = video[0]  # [3, H, W]
    outs = []
    for n in range(N):
        m0 = gt_masks[0, n].clamp_min(0.0)
        mass = m0.sum().clamp_min(1.0)
        fg_proto = (v0 * m0[None]).sum((1, 2)) / mass
        bg_m = (1.0 - m0).clamp_min(0.0)
        bg_proto = (v0 * bg_m[None]).sum((1, 2)) / bg_m.sum().clamp_min(1.0)
        d_fg = ((video - fg_proto.view(1, 3, 1, 1)) ** 2).sum(1)
        d_bg = ((video - bg_proto.view(1, 3, 1, 1)) ** 2).sum(1)
        outs.append(torch.sigmoid(12.0 * (d_bg - d_fg)))
    return torch.stack(outs, dim=1)


def raft(device):
    if "raft" not in _M:
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        _M["raft"] = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval().requires_grad_(False)
    return _M["raft"]


def depth_anything(device, name="depth-anything/Depth-Anything-V2-Small-hf"):
    if "depth" not in _M:
        from transformers import AutoModelForDepthEstimation
        _M["depth"] = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval().requires_grad_(False)
    return _M["depth"]


def seg_loss(video: torch.Tensor, gt_masks: torch.Tensor, device) -> torch.Tensor:
    pred = sam2_video_predictor_differentiable(device)
    if pred is None:
        segs = _soft_prototype_seg_masks(video, gt_masks)
    else:
        v = video.permute(0, 2, 3, 1) * 255.0
        state = pred.init_state(v)
        pred.reset_state(state)
        for n in range(gt_masks.shape[1]):
            pred.add_new_mask(state, frame_idx=0, obj_id=n, mask=gt_masks[0, n] > 0.5)
        segs = torch.stack([lg.squeeze(1).sigmoid() for _, _, lg in pred.propagate_in_video(state)]).reshape(gt_masks.shape)
    inter = (segs * gt_masks).sum((2, 3))
    union = segs.sum((2, 3)) + gt_masks.sum((2, 3)) - inter + 1e-6
    return (1 - inter / union).mean()


def _pad8(v: torch.Tensor) -> torch.Tensor:
    H, W = v.shape[-2:]
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    return F.pad(v, (0, pw, 0, ph), mode="replicate") if (ph or pw) else v


def _flows(model, v):
    vp = _pad8(v)
    return model(vp[:-1], vp[1:], num_flow_updates=12)[-1]


def flow_loss(video: torch.Tensor, gt_video: torch.Tensor, device) -> torch.Tensor:
    m = raft(device)
    v = video * 2 - 1
    with torch.no_grad():
        f_gt = _flows(m, gt_video * 2 - 1)
    return (_flows(m, v) - f_gt).abs().mean()


def _depth(model, v):
    H, W = v.shape[-2:]
    x = F.interpolate(v, size=(518, 518), mode="bicubic", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=v.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=v.device).view(1, 3, 1, 1)
    d = model(pixel_values=(x - mean) / std).predicted_depth
    d = F.interpolate(d[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0]
    lo, hi = d.amin((1, 2), keepdim=True), d.amax((1, 2), keepdim=True)
    return (d - lo) / (hi - lo + 1e-6) * 255.0


def depth_loss(video: torch.Tensor, gt_video: torch.Tensor, device) -> torch.Tensor:
    m = depth_anything(device)
    with torch.no_grad():
        d_gt = _depth(m, gt_video)
    return (_depth(m, video) - d_gt).abs().mean() / 255.0


ORO_LOSSES = {"seg": seg_loss, "flow": flow_loss, "depth": depth_loss}
