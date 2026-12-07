"""Training entry point (one run = one model x method x data x seed).

    torchrun --nproc_per_node 4 -m sibpo.train.launch \
        --model cosmos25_2b --method sibpo --data mixture_full train.seed=0

Trainer by ``method.trainer``: rl | sft | dynamicsboost | oro.
"""
from __future__ import annotations

import argparse

from ..config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--data", default="mixture_full")
    ap.add_argument("--extra", action="append", default=[], help="extra yaml files merged last")
    ap.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. train.seed=1")
    a = ap.parse_args(argv)
    cfg = load_config(a.model, a.method, a.data, a.overrides, a.extra)
    kind = cfg.method.trainer
    if kind == "rl":
        from .rl_trainer import RLTrainer as T
    elif kind == "sft":
        from .supervised_trainers import SFTTrainer as T
    elif kind == "dynamicsboost":
        from .supervised_trainers import DynamicsBoostTrainer as T
    elif kind == "oro":
        from .supervised_trainers import OROTrainer as T
    else:
        raise ValueError(kind)
    T(cfg).train()


if __name__ == "__main__":
    main()
