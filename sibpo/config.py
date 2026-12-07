"""Config loading: ``base.yaml`` <- model <- method <- data <- dotlist overrides.

Example:
    cfg = load_config(model="cosmos25_2b", method="sibpo", data="mixture_full",
                      overrides=["train.seed=1", "train.lr=3e-5"])
"""
from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "configs"


def _yaml(kind: str, name: str) -> DictConfig:
    p = Path(name)
    if p.parent == Path(".") and p.suffix not in {".yaml", ".yml"}:
        p = CONF / kind / f"{name}.yaml"
    return OmegaConf.load(p)


def load_config(model: str, method: str, data: str = "mixture_full", overrides: list[str] | None = None,
                extra: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.load(CONF / "base.yaml")
    cfg = OmegaConf.merge(cfg, _yaml("models", model), _yaml("methods", method), _yaml("data", data))
    for e in extra or []:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(e))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    cfg.run.name = cfg.run.get("name") or f"{cfg.model.key}__{cfg.method.name}__{cfg.data.name}__s{cfg.train.seed}"
    OmegaConf.resolve(cfg)
    return cfg


def run_dir(cfg) -> Path:
    return Path(os.environ.get("SIBPO_OUT", "outputs")) / "runs" / cfg.run.name


def to_dict(cfg) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)
