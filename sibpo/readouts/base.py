"""Outcome readouts phi: video -> outcome cell (Section 3.1, Appendix B).

Every video readout in the paper is a finite set of outcome cells with the
indicator kernel, plus one extra cell for unreadable videos.  Readouts are
frozen programs, fixed before training, and always differ from the
evaluation judges.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch


@dataclass
class ReadoutResult:
    cells: torch.Tensor                    # [B] long, in [0, num_cells); num_cells-1 = unreadable
    raw: list = field(default_factory=list)  # per-video raw measurement (landing frame, angle, ...)

    @property
    def readable(self) -> torch.Tensor:
        return self.cells != self.cells.new_tensor(-1)


class Readout(ABC):
    name: str = "readout"
    num_cells: int = 2

    @property
    def unreadable_cell(self) -> int:
        return self.num_cells - 1

    @abstractmethod
    def __call__(self, videos: torch.Tensor, metas: list[dict]) -> ReadoutResult:
        """videos: [B, T, H, W, 3] uint8 (CPU or GPU); metas: per-video history metadata."""

    def distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Training-readout distance in [0, 1] used by Flow-GRPO-style single comparison."""
        return (a != b).to(torch.float64)


class OrdinalCellsMixin:
    """Distance |a - b| / (n_ordered - 1) on ordered cells; unreadable is at distance 1."""

    n_ordered: int
    circular: bool = False

    def distance(self, a, b):
        ua, ub = a == self.unreadable_cell, b == self.unreadable_cell
        d = (a - b).abs().to(torch.float64)
        if self.circular:
            d = torch.minimum(d, self.n_ordered - d)
            d = d / (self.n_ordered // 2)
        else:
            d = d / max(self.n_ordered - 1, 1)
        d = torch.where(ua | ub, torch.ones_like(d), d)
        return torch.where(ua & ub, torch.zeros_like(d), d)


class FlippedReadout(Readout):
    """Judge-accuracy sweep (Table S8): flip readouts with probability eta.

    Generated and recorded videos are flipped alike.  For more than two
    readable cells a flip moves to a uniformly random *other* readable cell.
    The flip is seeded per (video id, step) so siblings flip independently.
    """

    def __init__(self, base: Readout, eta: float, seed: int = 0):
        self.base, self.eta, self.seed = base, eta, seed
        self.name = f"{base.name}+flip{eta}"
        self.num_cells = base.num_cells

    def __call__(self, videos, metas):
        res = self.base(videos, metas)
        return ReadoutResult(self.flip(res.cells, [m.get("flip_key", i) for i, m in enumerate(metas)]), res.raw)

    def flip(self, cells: torch.Tensor, keys) -> torch.Tensor:
        out = cells.clone()
        n_read = self.num_cells - 1
        for i, k in enumerate(keys):
            g = torch.Generator().manual_seed(hash((self.seed, str(k))) % (2**31))
            if int(cells[i]) == self.unreadable_cell or torch.rand((), generator=g) >= self.eta:
                continue
            if n_read == 2:
                out[i] = 1 - cells[i]
            else:
                choices = [c for c in range(n_read) if c != int(cells[i])]
                out[i] = choices[int(torch.randint(len(choices), (), generator=g))]
        return out

    def distance(self, a, b):
        return self.base.distance(a, b)
