"""Reward -> advantage estimators for every method in the paper."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .running_scale import RunningScale
from .sibling_reward import loo_sibling_baseline, mean_of_others, sibling_paired_reward


@dataclass
class AdvantageConfig:
    reward: str = "sibling"         # sibling | record_kernel | record_distance | external
    M: int | None = None            # truncation order; None -> G-2 (lam != 0) or G-1 (lam == 0)
    lam: float = 1.0                # weight of the sibling term
    baseline: str = "loo"           # loo | mean_others | group_mean | none
    scale: str = "running"          # running | group_std | none
    std_eps: float = 1e-4
    clip: float | None = 5.0
    bonus_weight: float = 0.0
    running_momentum: float = 0.9

    @classmethod
    def from_dict(cls, d: dict | None) -> "AdvantageConfig":
        d = dict(d or {})
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


@dataclass
class AdvantageOut:
    advantages: torch.Tensor
    rewards: torch.Tensor
    baselines: torch.Tensor
    centered: torch.Tensor
    scale: float | torch.Tensor
    extras: dict = field(default_factory=dict)


def _group_mean(r: torch.Tensor) -> torch.Tensor:
    return r.mean(-1, keepdim=True).expand_as(r)


def compute_rewards(cfg: AdvantageConfig, K=None, k_y=None, d_y=None, external=None, bonus=None,
                    order_weights=None, additive_penalty=None):
    extras = {}
    if cfg.reward == "sibling":
        out = sibling_paired_reward(K, k_y, cfg.M, cfg.lam, order_weights=order_weights)
        r = out.reward
        extras.update(omega=out.omega, rho=out.rho)
    elif cfg.reward == "record_kernel":
        r = k_y.to(torch.float64)
    elif cfg.reward == "record_distance":
        r = -d_y.to(torch.float64)
    elif cfg.reward == "external":
        r = external.to(torch.float64)
    else:
        raise ValueError(f"unknown reward type {cfg.reward}")
    if cfg.bonus_weight and bonus is not None:
        r = r + cfg.bonus_weight * bonus.to(torch.float64)
        extras["bonus"] = bonus
    if additive_penalty is not None:
        r = r + additive_penalty.to(torch.float64)
    return r, extras


def compute_advantages(
    cfg: AdvantageConfig,
    K: torch.Tensor | None = None,
    k_y: torch.Tensor | None = None,
    d_y: torch.Tensor | None = None,
    external: torch.Tensor | None = None,
    bonus: torch.Tensor | None = None,
    running_scale: RunningScale | None = None,
    update_running_scale: bool = True,
    order_weights: torch.Tensor | None = None,
    additive_penalty: torch.Tensor | None = None,
) -> AdvantageOut:
    """All tensors are [P, G] (or [P, G, G] for K). P histories, G siblings."""
    r, extras = compute_rewards(cfg, K, k_y, d_y, external, bonus,
                                order_weights=order_weights, additive_penalty=additive_penalty)

    if cfg.baseline == "loo":
        if cfg.reward == "sibling":
            b = loo_sibling_baseline(K, k_y, cfg.M, cfg.lam, order_weights=order_weights)
            if cfg.bonus_weight and bonus is not None:
                b = b + cfg.bonus_weight * mean_of_others(bonus.to(torch.float64))
            if additive_penalty is not None:
                b = b + mean_of_others(additive_penalty.to(torch.float64))
        else:
            b = mean_of_others(r)
    elif cfg.baseline == "mean_others":
        b = mean_of_others(r)
    elif cfg.baseline == "group_mean":
        b = _group_mean(r)
    elif cfg.baseline == "none":
        b = torch.zeros_like(r)
    else:
        raise ValueError(cfg.baseline)
    centered = r - b

    if cfg.scale == "running":
        if running_scale is None:
            raise ValueError("scale='running' needs a RunningScale instance")
        c = running_scale.scale_for_batch(centered)
        adv = centered / c
        if update_running_scale:
            running_scale.update(centered)
    elif cfg.scale == "group_std":
        std = r.std(-1, unbiased=False, keepdim=True)
        c = std + cfg.std_eps
        adv = centered / c
    elif cfg.scale == "none":
        c = 1.0
        adv = centered
    else:
        raise ValueError(cfg.scale)

    if cfg.clip is not None:
        adv = adv.clamp(-cfg.clip, cfg.clip)
    return AdvantageOut(adv.to(torch.float32), r, b, centered, c, extras)


PRESETS: dict[str, dict] = {
    "sibpo": dict(reward="sibling", M=None, lam=1.0, baseline="loo", scale="running"),
    "sibpo_m0": dict(reward="sibling", M=0, lam=1.0, baseline="loo", scale="running"),
    "sibpo_lam0.5": dict(reward="sibling", M=None, lam=0.5, baseline="loo", scale="running"),
    "sibpo_lam1.5": dict(reward="sibling", M=None, lam=1.5, baseline="loo", scale="running"),
    "sibpo_group_mean": dict(reward="sibling", M=None, lam=1.0, baseline="group_mean", scale="running"),
    "sibpo_mean_others": dict(reward="sibling", M=None, lam=1.0, baseline="mean_others", scale="running"),
    "sibpo_group_std": dict(reward="sibling", M=None, lam=1.0, baseline="group_mean", scale="group_std"),
    "grpo_plus_sibling": dict(reward="sibling", M=None, lam=1.0, baseline="group_mean", scale="group_std"),
    "success_count": dict(reward="sibling", M=None, lam=0.0, baseline="loo", scale="running"),
    "single_comparison": dict(reward="record_kernel", baseline="group_mean", scale="group_std"),
    "flow_grpo": dict(reward="record_distance", baseline="group_mean", scale="group_std"),
    "rlvr_world": dict(reward="external", baseline="group_mean", scale="group_std"),
    "diverse_grpo": dict(reward="record_distance", baseline="group_mean", scale="group_std", bonus_weight=0.5),
    "ebft": dict(reward="external", baseline="mean_others", scale="running"),
}


def preset(name: str, **overrides) -> AdvantageConfig:
    d = dict(PRESETS[name])
    d.update({k: v for k, v in overrides.items() if v is not None})
    return AdvantageConfig.from_dict(d)
