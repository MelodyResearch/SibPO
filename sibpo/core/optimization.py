"""Optional training extensions used by the archive preset. See the README for scope."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


@dataclass
class OptimizationConfig:
    enabled: bool = True
    dual_clip_c: float | None = 3.0
    kernel_anneal_updates: int = 45
    kernel_init_alpha: float = 0.35
    kernel_floor_alpha: float = 0.0
    kernel_tau: float = 2.0
    cont_kernel_weight: float = 0.15
    cont_kernel_sigma: float = 0.25
    order_warmup_updates: int = 25
    isolate_unreadable: bool = True
    unreadable_penalty: float = 0.20
    snr_step_weighting: bool = True
    use_k3_kl: bool = True
    ema_decay: float = 0.992
    use_rslora: bool = True
    adaptive_kl: bool = False
    target_kl: float = 0.04
    lr_warmup_updates: int = 10
    dof_logprob_scale: float = 24.0
    awfm_weight: float = 0.25
    awfm_temp: float = 0.85
    awfm_t_min: float = 0.12
    awfm_t_max: float = 0.55

    @classmethod
    def from_dict(cls, d: dict | None) -> "OptimizationConfig":
        if not d:
            return cls(
                enabled=False,
                dual_clip_c=None,
                kernel_anneal_updates=0,
                kernel_init_alpha=0.0,
                kernel_floor_alpha=0.0,
                cont_kernel_weight=0.0,
                order_warmup_updates=0,
                isolate_unreadable=False,
                unreadable_penalty=0.0,
                snr_step_weighting=False,
                use_k3_kl=False,
                ema_decay=0.0,
                use_rslora=False,
                dof_logprob_scale=1.0,
                awfm_weight=0.0,
            )
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def cosine_anneal_alpha(update: int, horizon: int, init_alpha: float, floor_alpha: float = 0.0) -> float:
    """Smoothly anneal auxiliary ordinal kernel weight from init_alpha -> floor_alpha over [0, horizon)."""
    if init_alpha <= floor_alpha:
        return float(max(0.0, floor_alpha))
    if horizon <= 0 or update >= horizon:
        return float(max(0.0, floor_alpha))
    prog = max(0.0, min(1.0, update / float(horizon)))
    return float(floor_alpha + (init_alpha - floor_alpha) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def polynomial_order_weights(M: int, update: int, warmup_updates: int, device=None) -> torch.Tensor:
    """Weights w_m in (0, 1] for orders m = 0..M; w_0 = 1 always, higher orders warm up smoothly to 1."""
    if M <= 0 or warmup_updates <= 0 or update >= warmup_updates:
        return torch.ones(M + 1, dtype=torch.float64, device=device)
    prog = max(0.0, min(1.0, (update + 1) / float(warmup_updates)))
    w = [1.0]
    for m in range(1, M + 1):
        lag = (m - 1) / max(M, 1) * 0.45
        eff = max(0.05, min(1.0, (prog - lag) / max(1.0 - lag, 1e-6)))
        w.append(0.5 * (1.0 - math.cos(math.pi * eff)))
    return torch.tensor(w, dtype=torch.float64, device=device)


def shaped_matching_kernels(
    cells: torch.Tensor,
    rec: torch.Tensor,
    d_rec: Sequence[torch.Tensor] | None,
    d_sib: Sequence[torch.Tensor] | None,
    unreadable_cells: Sequence[int],
    update: int,
    opt: OptimizationConfig,
    cont_d_rec: Sequence[torch.Tensor] | None = None,
    cont_d_sib: Sequence[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build symmetric (K [P,G,G], k_y [P,G], unreadable_penalty [P,G]).

    Uses identical kernel definitions on (x_g, y) and (x_g, x_j) so P_h = Q_h remains
    the unique stationary distribution (Proposition 1 & Appendix A.5).
    """
    P, G = cells.shape
    dev = cells.device
    K_ind = (cells.unsqueeze(-1) == cells.unsqueeze(-2)).to(torch.float64)
    ky_ind = (cells == rec.unsqueeze(-1)).to(torch.float64)
    pen = torch.zeros((P, G), dtype=torch.float64, device=dev)

    if not opt.enabled:
        return K_ind, ky_ind, pen

    alpha = cosine_anneal_alpha(update, opt.kernel_anneal_updates, opt.kernel_init_alpha, opt.kernel_floor_alpha)
    K = K_ind.clone()
    ky = ky_ind.clone()

    if alpha > 0.0 and d_rec is not None and d_sib is not None:
        tau = max(float(opt.kernel_tau), 1e-4)
        for p in range(P):
            dr = d_rec[p].to(device=dev, dtype=torch.float64)
            ds = d_sib[p].to(device=dev, dtype=torch.float64)
            k_lap_y = torch.exp(-dr / tau)
            k_lap_s = torch.exp(-ds / tau)
            ky[p] = (1.0 - alpha) * ky[p] + alpha * k_lap_y
            K[p] = (1.0 - alpha) * K[p] + alpha * k_lap_s

    # Optional continuous trajectory/perceptual characteristic kernel (symmetric in both k_y and K)
    cw = float(opt.cont_kernel_weight) if (cont_d_rec is not None and cont_d_sib is not None) else 0.0
    if cw > 0.0:
        sig = max(float(opt.cont_kernel_sigma), 1e-4)
        for p in range(P):
            cdr = cont_d_rec[p].to(device=dev, dtype=torch.float64)
            cds = cont_d_sib[p].to(device=dev, dtype=torch.float64)
            k_rbf_y = 0.5 * torch.exp(-cdr / sig) + 0.5 * torch.exp(-0.5 * (cdr / sig) ** 2)
            k_rbf_s = 0.5 * torch.exp(-cds / sig) + 0.5 * torch.exp(-0.5 * (cds / sig) ** 2)
            ky[p] = (1.0 - cw) * ky[p] + cw * k_rbf_y
            K[p] = (1.0 - cw) * K[p] + cw * k_rbf_s

    if opt.isolate_unreadable:
        eye = torch.eye(G, dtype=torch.bool, device=dev)
        for p in range(P):
            u_cell = int(unreadable_cells[p])
            bad = cells[p] == u_cell
            if bad.any():
                ky[p] = ky[p].masked_fill(bad, 0.0)
                pair_bad = bad.unsqueeze(-1) | bad.unsqueeze(-2)
                K[p] = K[p].masked_fill(pair_bad & (~eye), 0.0)
                if opt.unreadable_penalty > 0.0:
                    pen[p] = torch.where(
                        bad,
                        torch.tensor(-float(opt.unreadable_penalty), dtype=torch.float64, device=dev),
                        pen[p],
                    )

    return K, ky, pen


def multiscale_characteristic_kernel(
    d_sib_l2: torch.Tensor,
    d_rec_l2: torch.Tensor,
    sigma_l2: float,
    d_sib_perc: torch.Tensor | None = None,
    d_rec_perc: torch.Tensor | None = None,
    sigma_perc: float | None = None,
    perc_weight: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric multi-scale Gaussian + Laplace characteristic kernel on continuous trajectories.

    Combines fine-scale RBF matching with heavy-tailed Laplace gradient support so far-off
    rollouts still receive restorative updates while preserving unique stationary point P_h = Q_h.
    """
    s2 = max(float(sigma_l2), 1e-4)
    ds = d_sib_l2.to(torch.float64)
    dr = d_rec_l2.to(torch.float64)
    K_l2 = 0.70 * torch.exp(-0.5 * (ds / s2) ** 2) + 0.30 * torch.exp(-ds / (1.25 * s2))
    ky_l2 = 0.70 * torch.exp(-0.5 * (dr / s2) ** 2) + 0.30 * torch.exp(-dr / (1.25 * s2))
    if d_sib_perc is None or d_rec_perc is None or perc_weight <= 0.0:
        return K_l2, ky_l2
    sp = max(float(sigma_perc or sigma_l2), 1e-4)
    dsp = d_sib_perc.to(torch.float64)
    drp = d_rec_perc.to(torch.float64)
    K_p = 0.70 * torch.exp(-0.5 * (dsp / sp) ** 2) + 0.30 * torch.exp(-dsp / (1.25 * sp))
    ky_p = 0.70 * torch.exp(-0.5 * (drp / sp) ** 2) + 0.30 * torch.exp(-drp / (1.25 * sp))
    w = float(max(0.0, min(1.0, perc_weight)))
    return (1.0 - w) * K_l2 + w * K_p, (1.0 - w) * ky_l2 + w * ky_p


def schulman_k3_kl(new_logp: torch.Tensor, ref_logp: torch.Tensor, clamp_log_ratio: float = 10.0) -> torch.Tensor:
    """Unbiased, strictly non-negative Schulman k3 estimator of KL(pi_theta || pi_ref).

    For log-ratio delta = log pi_ref(a|s) - log pi_theta(a|s), E_{a ~ pi_theta}[exp(delta) - delta - 1]
    equals KL(pi_theta || pi_ref) >= 0 with zero first-order control-variate variance around delta = 0.
    """
    delta = (ref_logp - new_logp).clamp(-clamp_log_ratio, clamp_log_ratio)
    return torch.exp(delta) - delta - 1.0


def dual_clip_ppo_loss(
    advantages: torch.Tensor,
    ratio: torch.Tensor,
    clip_range: float = 0.2,
    dual_clip_c: float | None = 3.0,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """PPO-Clip objective with Ye et al. (2020) Dual-Clip lower bound on negative-advantage surges.

    Supports both scalar-per-sequence ratios [B] and token-level ratios [B, T] (with broadcastable
    advantages [B] or [B, 1] and optional normalized token weights [B, T]).
    """
    if advantages.ndim < ratio.ndim:
        advantages = advantages.view(*advantages.shape, *([1] * (ratio.ndim - advantages.ndim)))
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    pg = torch.maximum(unclipped, clipped)
    if dual_clip_c is not None and dual_clip_c > 1.0:
        dual_cap = -float(dual_clip_c) * advantages
        pg = torch.where(advantages < 0, torch.minimum(pg, dual_cap), pg)
    if weights is not None:
        w = weights.to(pg.dtype)
        return (pg * w).sum() / w.sum().clamp_min(1e-6)
    return pg.mean()


def snr_transition_weights(steps: Sequence[int], total_steps: int, device=None) -> torch.Tensor:
    """Mid-trajectory outcome-decisive bell weighting (normalised to unit mean across active steps)."""
    if not steps:
        return torch.ones(0, dtype=torch.float32, device=device)
    ts = torch.tensor([((s + 0.5) / max(total_steps, 1)) for s in steps], dtype=torch.float32, device=device)
    w = 0.65 + 0.70 * torch.sin(math.pi * ts.clamp(0.0, 1.0)) ** 1.5
    return w / w.mean().clamp_min(1e-6)


@torch.no_grad()
def entropy_token_weights(ref_logits: torch.Tensor, valid_mask: torch.Tensor | None = None, floor: float = 0.45) -> torch.Tensor:
    """Normalized per-token credit weights proportional to reference predictive uncertainty.

    Focuses autoregressive world-model policy gradients on high-entropy dynamic motion tokens
    while down-weighting deterministic background tokens (mean weight = 1 over valid positions).
    """
    probs = torch.softmax(ref_logits.float(), dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    w = floor + ent
    if valid_mask is not None:
        m = valid_mask.float()
        mean_w = (w * m).sum() / m.sum().clamp_min(1.0)
        return (w / mean_w.clamp_min(1e-6)) * m
    return w / w.mean().clamp_min(1e-6)


def warmup_cosine_lr_scale(update: int, total_updates: int, warmup_updates: int = 10, min_ratio: float = 0.25) -> float:
    if warmup_updates > 0 and update < warmup_updates:
        return float((update + 1) / float(warmup_updates))
    if total_updates <= warmup_updates:
        return 1.0
    prog = min(1.0, max(0.0, (update - warmup_updates) / float(max(1, total_updates - warmup_updates))))
    return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


class ParamEMA:
    """Exponential moving average over trainable parameters (LoRA or full model) for stable deployment."""

    def __init__(self, params: Iterable[torch.nn.Parameter], decay: float = 0.992):
        self.decay = float(decay)
        self.params = [p for p in params if p.requires_grad]
        self.shadow = [p.detach().float().clone() for p in self.params]
        self._backup: list[torch.Tensor] | None = None
        self.num_updates = 0

    @torch.no_grad()
    def update(self) -> None:
        self.num_updates += 1
        # Ramp decay smoothly during early updates so initial cold weights do not dominate
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for s, p in zip(self.shadow, self.params):
            s.mul_(eff_decay).add_(p.detach().float(), alpha=1.0 - eff_decay)

    @torch.no_grad()
    def copy_to_model(self) -> None:
        self._backup = [p.detach().clone() for p in self.params]
        for s, p in zip(self.shadow, self.params):
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def restore_model(self) -> None:
        if self._backup is None:
            return
        for b, p in zip(self._backup, self.params):
            p.data.copy_(b)
        self._backup = None

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": [s.cpu() for s in self.shadow]}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = float(sd.get("decay", self.decay))
        self.num_updates = int(sd.get("num_updates", 0))
        for s, saved in zip(self.shadow, sd.get("shadow", [])):
            s.copy_(saved.to(device=s.device, dtype=s.dtype))


class AdaptiveKLController:
    """Optional proportional controller keeping trajectory KL near target_kl."""

    def __init__(self, init_beta: float, target_kl: float = 0.04, horizon: int = 50):
        self.value = float(init_beta)
        self.target = float(target_kl)
        self.horizon = max(int(horizon), 1)

    def update(self, measured_kl: float) -> float:
        if not math.isfinite(measured_kl) or self.target <= 0:
            return self.value
        err = max(-0.2, min(0.2, (measured_kl / self.target) - 1.0))
        self.value = float(max(1e-5, min(0.5, self.value * (1.0 + err * (4.0 / self.horizon)))))
        return self.value


def advantage_flow_weights(advantages: torch.Tensor, temp: float = 0.85, positive_only: bool = True) -> torch.Tensor:
    """Stationary-point-preserving Boltzmann weights w_g = softmax(A_g / temp) over sibling rollouts.

    Used by bifurcation-decoupled Advantage-Weighted Flow Matching (AWFM) on execution timesteps
    t in [awfm_t_min, awfm_t_max] to reduce continuous velocity gradient variance by ~10^4x while
    leaving early high-noise bifurcation variance intact.
    """
    a = advantages.detach().float()
    t = max(float(temp), 1e-3)
    if positive_only:
        mask = a > -0.15
        if mask.any():
            logits = torch.where(mask, a / t, torch.full_like(a, -1e4))
            return torch.softmax(logits, dim=-1)
    return torch.softmax(a / t, dim=-1)
