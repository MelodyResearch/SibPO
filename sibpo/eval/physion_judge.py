"""Physion official-style readout (SlotFormer protocol) applied to generated continuations.

Judge = frozen STEVE slot encoder (SlotFormer release, pretrained/steve_physion_params/model_10.pth)
      + PhysionReadout head (pairwise slot relations, max over time) fitted on the
        Physion READOUT-FITTING subset (scripts/05_build_readouts.py --physion-judge).
A continuation is judged on [visible prefix + generated frames], both at the model's
Physion frame rate, resized to 128 x 128 and normalised to [-1, 1] like SlotFormer.

Human data (Bear et al., 2021): scripts/02_download_data.sh fetches model_human_results.zip;
scripts/04_prepare_histories.py --physion writes physion/human_responses.csv and
scripts/06_build_reference_records.py the record tables physion_stimuli / physion_human_responses;
human agreement metrics are computed from records (sibpo.eval.metrics.physion_pass).
"""
from __future__ import annotations

import csv
import importlib.util
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

SLOTFORMER = os.environ.get("SLOTFORMER_ROOT", "third_party/SlotFormer")


def _params(path):
    spec = importlib.util.spec_from_file_location("sf_params", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SlotFormerParams()


class PhysionJudge:
    def __init__(self, device, steve_ckpt=None, readout_ckpt=None, max_frames: int = 75):
        sys.path.insert(0, SLOTFORMER)
        sys.path.insert(0, os.path.join(SLOTFORMER, "slotformer", "base_slots"))
        from models import build_model as build_slots  # SlotFormer base_slots models

        self.device = device
        p = _params(os.path.join(SLOTFORMER, "slotformer/base_slots/configs/steve_physion_params.py"))
        p.dvae_dict["dvae_ckp_path"] = os.path.join(SLOTFORMER, p.dvae_dict["dvae_ckp_path"])
        self.steve = build_slots(p).to(device).eval()
        sd = torch.load(steve_ckpt or os.path.join(SLOTFORMER, "pretrained/steve_physion_params/model_10.pth"), map_location="cpu")
        self.steve.load_state_dict(sd.get("state_dict", sd))
        from slotformer.physion_vqa.models.readout import PhysionReadout

        rp = _params(os.path.join(SLOTFORMER, "slotformer/physion_vqa/configs/readout_physion_params.py"))
        self.readout = PhysionReadout(readout_dict=rp.readout_dict).to(device).eval()
        rk = readout_ckpt or os.path.join(os.environ.get("SIBPO_CKPT", "checkpoints"), "physion_judge", "readout.pth")
        if os.path.exists(rk):
            self.readout.load_state_dict(torch.load(rk, map_location="cpu"))
        self.max_frames = max_frames

    @staticmethod
    def preprocess(frames_uint8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames_uint8).permute(0, 3, 1, 2).float() / 127.5 - 1  # [T, 3, H, W]
        return F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False, antialias=True)

    @torch.no_grad()
    def slots(self, frames_uint8: np.ndarray) -> torch.Tensor:
        x = self.preprocess(frames_uint8)
        if len(x) > self.max_frames:
            x = x[np.linspace(0, len(x) - 1, self.max_frames).round().astype(int)]
        return self.steve({"img": x[None].to(self.device)})["slots"]          # [1, T, N, C]

    @torch.no_grad()
    def contact_probabilities(self, prefix: np.ndarray, continuations: np.ndarray, prefix_stride: int = 1) -> np.ndarray:
        """prefix [Tp, H, W, 3] (native), continuations [n, T, H, W, 3] (first frame = last prefix frame)."""
        out = []
        from ..data.histories import _resize_crop
        H, W = continuations.shape[2:4]
        x = torch.from_numpy(prefix[::prefix_stride]).permute(0, 3, 1, 2).float()
        pre = _resize_crop(x, H, W).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        for c in continuations:
            video = np.concatenate([pre[:-1], c], 0)
            logit = self.readout({"slots": self.slots(video)})["logits"]
            out.append(float(torch.sigmoid(logit)))
        return np.asarray(out)


def fit_readout(judge: PhysionJudge, videos: list[np.ndarray], labels: list[int], epochs: int = 50, lr: float = 1e-3,
                out_path: str | None = None, seed: int = 0):
    """Fit the PhysionReadout head on slots of full readout-subset videos (frozen STEVE)."""
    torch.manual_seed(seed)
    feats = [judge.slots(v)[0].cpu() for v in videos]
    y = torch.tensor(labels, dtype=torch.float32)
    head = judge.readout.train()
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(len(feats))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            T = min(feats[j].shape[0] for j in idx)
            s = torch.stack([feats[j][:T] for j in idx]).to(judge.device)
            logits = head({"slots": s})["logits"]
            loss = F.binary_cross_entropy_with_logits(logits, y[idx].to(judge.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(head.state_dict(), out_path)
    return head
