"""Base-model trajectories for DPH-RL's forward KL (generator-based, presampled once).

scripts/08_dph_presample.py writes one file per training history:
    $SIBPO_OUT/presample/<model key>/<hid>.pt = {"latents": [N, S+1, ...] fp16, "logp": [N, S] fp32}
"""
from __future__ import annotations

from pathlib import Path

import torch


class PresampleStore:
    def __init__(self, root, device):
        self.root = Path(root)
        self.device = device

    def path(self, hid: str) -> Path:
        return self.root / f"{hid}.pt"

    def get(self, hid: str, n: int):
        st = torch.load(self.path(hid), map_location="cpu")
        idx = torch.randperm(st["latents"].shape[0])[:n]
        return st["latents"][idx].float().to(self.device), st["logp"][idx].float()

    def put(self, hid: str, latents: torch.Tensor, logp: torch.Tensor):
        self.root.mkdir(parents=True, exist_ok=True)
        torch.save({"latents": latents.half().cpu(), "logp": logp.float().cpu()}, self.path(hid))
