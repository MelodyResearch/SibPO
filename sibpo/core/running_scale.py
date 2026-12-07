"""Batch-constant advantage scale c of Eq. (5), with optional EMA bias correction and Winsorization."""
from __future__ import annotations

import torch
import torch.distributed as dist


class RunningScale:
    def __init__(
        self,
        momentum: float = 0.9,
        eps: float = 1e-6,
        init: float | None = None,
        debiased: bool = False,
        winsor_quantile: float | None = None,
    ):
        self.momentum = momentum
        self.eps = eps
        self.value: float | None = init
        self.num_updates = 0
        self.debiased = debiased
        self.winsor_quantile = winsor_quantile

    def _batch_stat(self, x: torch.Tensor) -> float:
        vals = x.detach().abs().to(torch.float64).flatten()
        if self.winsor_quantile is not None and 0.5 < self.winsor_quantile < 1.0:
            if dist.is_initialized():
                # OnceSampler assigns equal numbers of histories to every rank.
                if dist.get_backend() == "nccl":
                    vals = vals.to(torch.device("cuda", torch.cuda.current_device()))
                shards = [torch.empty_like(vals) for _ in range(dist.get_world_size())]
                dist.all_gather(shards, vals.contiguous())
                vals = torch.cat(shards)
            if vals.numel() < 8:
                return float(vals.mean())

            cap = torch.quantile(vals, float(self.winsor_quantile))
            return float(vals.clamp_max(cap).mean())
        s = vals.sum()
        n = torch.tensor(float(vals.numel()), dtype=torch.float64, device=s.device)
        if dist.is_available() and dist.is_initialized():
            buf = torch.stack([s, n])
            if dist.get_backend() == "nccl":
                buf = buf.to(torch.device("cuda", torch.cuda.current_device()))
            dist.all_reduce(buf)
            s, n = buf[0], buf[1]
        return float(s / n.clamp_min(1.0))

    def scale_for_batch(self, centered: torch.Tensor) -> float:
        """Constant c used for THIS batch (does not look at this batch unless cold)."""
        if self.value is None:
            self.value = max(self._batch_stat(centered), self.eps)
            return max(self.value, self.eps)
        if self.debiased and self.num_updates > 0:
            corr = 1.0 - (self.momentum ** self.num_updates)
            return max(self.value / max(corr, 1e-6), self.eps)
        return max(self.value, self.eps)

    def update(self, centered: torch.Tensor) -> None:
        """Fold this batch into the running average (call after the update)."""
        m = self._batch_stat(centered)
        if self.num_updates == 0 and self.value is None:
            self.value = m if not self.debiased else (1.0 - self.momentum) * m
        elif self.debiased and self.num_updates == 0:
            self.value = (1.0 - self.momentum) * m
        else:
            self.value = self.momentum * self.value + (1.0 - self.momentum) * m
        self.num_updates += 1

    def state_dict(self):
        return {
            "momentum": self.momentum,
            "value": self.value,
            "num_updates": self.num_updates,
            "debiased": self.debiased,
            "winsor_quantile": self.winsor_quantile,
        }

    def load_state_dict(self, sd):
        self.momentum = sd["momentum"]
        self.value = sd["value"]
        self.num_updates = sd["num_updates"]
        self.debiased = bool(sd.get("debiased", False))
        self.winsor_quantile = sd.get("winsor_quantile", None)
