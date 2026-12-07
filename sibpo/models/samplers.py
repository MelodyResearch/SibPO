"""Stochastic samplers with tractable per-transition log-probabilities.

Every post-training method in the paper uses "the stochastic sampler as in
Flow-GRPO" (Section 4.3, Algorithm S1) with 10 steps, and deployment uses the
same sampler (Appendix I).  Two families are needed:

* flow matching (Cosmos-Predict2.5, Wan2.2):    x_t = (1 - s) x_0 + s eps,
  model output v = eps - x_0.  We use the marginal-preserving SDE of Flow-GRPO
  (``sde_step_flow``), where ``noise_level`` is the 'a' of Flow-GRPO and the
  spread-matched controls multiply it by {1, 1.2, ..., 2} (Appendix C).
* v-prediction DDPM (CogVideoX1.5): DDIM with eta > 0 (``ddim_step_vpred``),
  which is Gaussian per transition exactly as in DDPO.

Both return (x_prev, log_prob, mean, std).  ``log_prob`` is averaged over the
*generated* entries (``mask`` = 1) so conditioning latents never contribute,
following Flow-GRPO's per-transition mean.

``deterministic=True`` gives the ODE sampler (Table S9 rows "ODE").
"""
from __future__ import annotations

import math

import torch

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    dims = tuple(range(1, x.ndim))
    if mask is None:
        return x.mean(dim=dims)
    mask = mask.to(x.dtype).expand_as(x)
    return (x * mask).sum(dim=dims) / mask.sum(dim=dims).clamp_min(1.0)


def gaussian_log_prob(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, mask=None) -> torch.Tensor:
    lp = -((x.detach() - mean) ** 2) / (2 * std**2) - torch.log(std) - LOG_SQRT_2PI
    return _masked_mean(lp, mask)


def sde_step_flow(
    v: torch.Tensor,
    x: torch.Tensor,
    sigma: torch.Tensor | float,
    sigma_next: torch.Tensor | float,
    noise_level: float = 0.7,
    sigma_max_for_std: float | None = None,
    prev_sample: torch.Tensor | None = None,
    generator: torch.Generator | list[torch.Generator] | None = None,
    mask: torch.Tensor | None = None,
    deterministic: bool = False,
    noise: torch.Tensor | None = None,
):
    """One Flow-GRPO SDE transition x_sigma -> x_sigma_next (sigma_next < sigma)."""
    v = v.float()
    x = x.float()
    B = x.shape[0]
    view = (B,) + (1,) * (x.ndim - 1)
    sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).expand(B).view(view)
    sigma_next = torch.as_tensor(sigma_next, dtype=torch.float32, device=x.device).expand(B).view(view)
    dt = sigma_next - sigma  # negative
    if deterministic:
        mean = x + dt * v
        std = torch.full_like(sigma, 1e-8)
        x_prev = mean if prev_sample is None else prev_sample.float()
        return x_prev, torch.zeros(B, device=x.device), mean, std
    s_std = sigma
    if sigma_max_for_std is not None:
        s_std = torch.where(sigma >= 1.0, torch.full_like(sigma, sigma_max_for_std), sigma)
    s_std = s_std.clamp(max=1.0 - 1e-4)
    std_dev_t = torch.sqrt(s_std / (1.0 - s_std)) * noise_level
    sig = sigma.clamp_min(1e-6)
    mean = x * (1 + std_dev_t**2 / (2 * sig) * dt) + v * (1 + std_dev_t**2 * (1 - sig) / (2 * sig)) * dt
    std = std_dev_t * torch.sqrt(-dt)
    if prev_sample is None:
        if noise is None:
            noise = _randn_like(x, generator)
        prev_sample = mean + std * noise
    prev_sample = prev_sample.float()
    if mask is not None:  # conditioning entries follow the deterministic path
        m = mask.to(x.dtype)
        prev_sample = m * prev_sample + (1 - m) * (x + dt * v)
    logp = gaussian_log_prob(prev_sample, mean, std, mask)
    return prev_sample, logp, mean, std


def ddim_step_vpred(
    v: torch.Tensor,
    x: torch.Tensor,
    alpha_t: torch.Tensor | float,
    alpha_prev: torch.Tensor | float,
    eta: float = 0.8,
    prev_sample: torch.Tensor | None = None,
    generator=None,
    mask: torch.Tensor | None = None,
    deterministic: bool = False,
    noise: torch.Tensor | None = None,
):
    """DDIM(eta) transition for a v-prediction model, alpha = alphas_cumprod."""
    v = v.float()
    x = x.float()
    B = x.shape[0]
    view = (B,) + (1,) * (x.ndim - 1)
    a_t = torch.as_tensor(alpha_t, dtype=torch.float32, device=x.device).expand(B).view(view)
    a_p = torch.as_tensor(alpha_prev, dtype=torch.float32, device=x.device).expand(B).view(view)
    x0 = a_t.sqrt() * x - (1 - a_t).sqrt() * v
    eps = (1 - a_t).sqrt() * x + a_t.sqrt() * v
    if deterministic:
        mean = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
        x_prev = mean if prev_sample is None else prev_sample.float()
        return x_prev, torch.zeros(B, device=x.device), mean, torch.full_like(a_t, 1e-8)
    var = (1 - a_p) / (1 - a_t).clamp_min(1e-8) * (1 - a_t / a_p.clamp_min(1e-8))
    std = (eta * var.clamp_min(0).sqrt()).clamp(max=(1 - a_p).clamp_min(0).sqrt() * 0.999)
    std = std.clamp_min(1e-6)
    mean = a_p.sqrt() * x0 + (1 - a_p - std**2).clamp_min(0).sqrt() * eps
    if prev_sample is None:
        if noise is None:
            noise = _randn_like(x, generator)
        prev_sample = mean + std * noise
    prev_sample = prev_sample.float()
    if mask is not None:
        m = mask.to(x.dtype)
        det = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
        prev_sample = m * prev_sample + (1 - m) * det
    logp = gaussian_log_prob(prev_sample, mean, std, mask)
    return prev_sample, logp, mean, std


def _randn_like(x: torch.Tensor, generator):
    if isinstance(generator, (list, tuple)):
        return torch.stack(
            [torch.randn(x.shape[1:], generator=g, device=g.device, dtype=x.dtype).to(x.device) for g in generator]
        )
    if generator is not None:
        return torch.randn(x.shape, generator=generator, device=generator.device, dtype=x.dtype).to(x.device)
    return torch.randn_like(x)


def kl_gaussian_same_std(mean: torch.Tensor, mean_ref: torch.Tensor, std: torch.Tensor, mask=None) -> torch.Tensor:
    """KL between two Gaussian transitions with shared std (Flow-GRPO's KL)."""
    return _masked_mean((mean - mean_ref) ** 2 / (2 * std**2), mask)
