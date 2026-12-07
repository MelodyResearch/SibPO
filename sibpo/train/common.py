"""Distributed setup, checkpointing and logging shared by all trainers.

Layout of a run directory ($SIBPO_OUT/runs/<run name>/):
    config.yaml            resolved config
    log.jsonl              one line per update (losses, reward stats, KL, IQR proxies)
    ckpt/update_XXXX.pt    LoRA weights + optimizer + running scale + sampler position
    final.pt               LoRA weights after the last update (consumed by every evaluator)
    DONE                   written last; the orchestrator skips runs that have it
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def setup_dist():
    if "RANK" in os.environ and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    return rank, world, device


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def all_reduce_grads(params, world: int):
    """Average LoRA grads across ranks (DDP without wrapping the peft model)."""
    if world == 1:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat)
    flat /= world
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off:off + n].view_as(g))
        off += n


def gather_cat(t: torch.Tensor) -> torch.Tensor:
    if not dist.is_initialized():
        return t
    out = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return torch.cat(out)


class JsonlLogger:
    def __init__(self, path: Path, enabled: bool):
        self.path, self.enabled = Path(path), enabled
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.wandb = None
        if enabled and os.environ.get("WANDB_PROJECT"):
            try:
                import wandb
                self.wandb = wandb.init(project=os.environ["WANDB_PROJECT"], name=self.path.parent.name, resume="allow")
            except Exception:  # pragma: no cover
                self.wandb = None

    def log(self, step: int, **kv):
        if not self.enabled:
            return
        kv = {k: (float(v) if isinstance(v, (torch.Tensor, np.floating, np.integer)) else v) for k, v in kv.items()}
        kv.update(step=step, elapsed_h=(time.time() - self.t0) / 3600)
        with open(self.path, "a") as f:
            f.write(json.dumps(kv) + "\n")
        if self.wandb is not None:
            self.wandb.log(kv, step=step)


def save_checkpoint(path: Path, **state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def latest_checkpoint(run_dir: Path):
    ck = sorted((Path(run_dir) / "ckpt").glob("update_*.pt"))
    return ck[-1] if ck else None
