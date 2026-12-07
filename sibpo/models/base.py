"""Model-agnostic world-model interface used by every trainer and evaluator.

A *history* h is a short clip (1 frame for PISA/Kubric, a visible prefix for
Physion) plus a prompt.  A world model encodes h once per group (Algorithm S1,
line 2), draws G siblings with independent initial AND per-step noise (line 4)
and stores the per-transition log-probabilities for PPO.

Concrete adapters (``cosmos25.py``, ``wan22.py``, ``cogvideox15.py``) implement
``encode``, ``_denoiser``, ``decode``, ``encode_video`` and ``schedule``.  The
sampling loop, log-prob recomputation, the KL to the reference (LoRA disabled),
the SFT / DPO denoising losses and the EBFT features are shared here.

Conventions
-----------
* All per-sample tensors in :class:`Cond` are batch-first.  ``gen_mask`` may be
  batch-broadcast (leading dim 1).  ``extra`` holds batch-independent tensors
  only (rotary tables, padding masks, ...), it is never repeated.
* Latents handled by the sampler are float32; the denoiser runs in ``dtype``.
"""
from __future__ import annotations

import contextlib
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

import torch

from .samplers import ddim_step_vpred, kl_gaussian_same_std, sde_step_flow


# ----------------------------------------------------------------------------
# containers
# ----------------------------------------------------------------------------
@dataclass
class HistoryBatch:
    ids: list[str]
    frames: torch.Tensor           # [P, Tc, 3, H, W] in [-1, 1]
    prompts: list[str]
    num_cond_latent_frames: int = 1


@dataclass
class Cond:
    prompt_embeds: torch.Tensor                    # [B, L, D]
    negative_prompt_embeds: torch.Tensor | None    # [B, L, D] or None (no CFG)
    cond_latents: torch.Tensor                     # [B, *latent_shape]
    gen_mask: torch.Tensor                         # [B or 1, ...] broadcastable to latents
    latent_shape: tuple
    extra: dict = field(default_factory=dict)      # batch-independent tensors only

    @property
    def batch_size(self) -> int:
        return self.prompt_embeds.shape[0]

    def _map(self, fn):
        def ap(t, may_broadcast=False):
            if t is None:
                return None
            if may_broadcast and t.shape[0] == 1 and self.batch_size != 1:
                return t
            return fn(t)
        return replace(
            self,
            prompt_embeds=ap(self.prompt_embeds),
            negative_prompt_embeds=ap(self.negative_prompt_embeds),
            cond_latents=ap(self.cond_latents),
            gen_mask=ap(self.gen_mask, may_broadcast=True),
        )

    def repeat_interleave(self, G: int) -> "Cond":
        return self._map(lambda t: t.repeat_interleave(G, dim=0))

    def index(self, idx) -> "Cond":
        return self._map(lambda t: t[idx])

    def to(self, device) -> "Cond":
        return self._map(lambda t: t.to(device))


@dataclass
class Trajectory:
    latents: torch.Tensor          # [B, S+1, *latent_shape]  x_T ... x_0 (float32)
    log_probs: torch.Tensor        # [B, S]
    cond: Cond                     # expanded to B
    num_steps: int
    final: torch.Tensor            # [B, *latent_shape], conditioning region restored


def seeded_generator(device, *keys) -> torch.Generator:
    """Deterministic, collision-free generator per (tag, seed, step, history, sibling)."""
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    g = torch.Generator(device=device)
    g.manual_seed(int.from_bytes(h[:8], "little") & ((1 << 63) - 1))
    return g


def _randn(shape, gen: torch.Generator | None, device) -> torch.Tensor:
    if gen is None:
        return torch.randn(shape, device=device, dtype=torch.float32)
    return torch.randn(shape, generator=gen, device=gen.device, dtype=torch.float32).to(device)


# ----------------------------------------------------------------------------
# world model base class
# ----------------------------------------------------------------------------
class WorldModel(ABC):
    kind: str = "flow"     # 'flow' (velocity, sigma in [0,1]) or 'vpred' (DDPM v-prediction)
    name: str = "base"

    def __init__(self, cfg: dict, device: torch.device, dtype=torch.bfloat16):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.guidance_scale: float = float(cfg.get("guidance_scale", 5.0))
        self.num_steps: int = int(cfg.get("num_steps", 10))
        self.noise_level: float = float(cfg.get("noise_level", 0.7))
        self.height: int = int(cfg.get("height", 256))
        self.width: int = int(cfg.get("width", 448))
        self.num_frames: int = int(cfg.get("num_frames", 25))
        self.fps: int = int(cfg.get("fps", 16))
        self.transformer: torch.nn.Module | None = None
        self.vae = None
        self._sched_cache: dict[int, dict] = {}

    # ---- to implement --------------------------------------------------------
    @abstractmethod
    def encode(self, hist: HistoryBatch) -> Cond: ...

    @abstractmethod
    def _denoiser(self, x: torch.Tensor, step_value: torch.Tensor, cond: Cond, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """Raw model output (velocity for flow, v for vpred) for model-input latents ``x``."""

    @abstractmethod
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """latents [B, *latent_shape] -> uint8 video [B, T, H, W, 3]."""

    @abstractmethod
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """video [B, T, 3, H, W] in [-1, 1] -> normalised latents [B, *latent_shape]."""

    @abstractmethod
    def _make_schedule(self, num_steps: int) -> dict: ...

    def schedule(self, num_steps: int) -> dict:
        if num_steps not in self._sched_cache:
            self._sched_cache[num_steps] = self._make_schedule(num_steps)
        return self._sched_cache[num_steps]

    # ---- reference model (LoRA disabled) -------------------------------------
    def _unwrap(self):
        m = self.transformer
        return getattr(m, "module", m)

    @contextlib.contextmanager
    def reference(self):
        m = self._unwrap()
        if hasattr(m, "disable_adapter"):
            with m.disable_adapter():
                yield
        else:
            yield

    # ---- guidance ------------------------------------------------------------
    def model_input(self, x: torch.Tensor, cond: Cond) -> torch.Tensor:
        m = cond.gen_mask.to(x.dtype)
        return m * x + (1 - m) * cond.cond_latents.to(x.dtype)

    def model_output(self, x: torch.Tensor, step_value: torch.Tensor, cond: Cond, guidance_scale: float | None = None):
        """CFG-combined model output; two passes (positive / negative) to bound memory."""
        w = self.guidance_scale if guidance_scale is None else guidance_scale
        x_in = self.model_input(x.float(), cond).to(self.dtype)
        pos = self._denoiser(x_in, step_value, cond, cond.prompt_embeds).float()
        if w is not None and w != 1.0 and cond.negative_prompt_embeds is not None:
            neg = self._denoiser(x_in, step_value, cond, cond.negative_prompt_embeds).float()
            pos = self._combine_cfg(pos, neg, w)
        return self._postprocess_output(pos, x.float(), cond)

    def _combine_cfg(self, pos, neg, w):
        return neg + w * (pos - neg)

    def _postprocess_output(self, out, x, cond):
        return out

    # ---- one transition ------------------------------------------------------
    def trainable_steps(self, num_steps: int) -> list[int]:
        """Transitions with a non-degenerate Gaussian (all of them for the flow SDE)."""
        tr = self.schedule(num_steps).get("trainable")
        return [i for i in range(num_steps) if tr is None or tr[i]]

    def _step(self, out, x, i, sched, prev_sample=None, noise=None, deterministic=False, noise_mult=1.0, cond=None):
        mask = cond.gen_mask if cond is not None else None
        if not deterministic and sched.get("trainable") is not None and not sched["trainable"][i]:
            deterministic = True
        if self.kind == "flow":
            s, s_next = sched["sigmas"][i], sched["sigmas"][i + 1]
            return sde_step_flow(out, x, s, s_next, self.noise_level * noise_mult,
                                 sigma_max_for_std=float(sched["sigmas"][1]), prev_sample=prev_sample,
                                 mask=mask, deterministic=deterministic, noise=noise)
        a_t, a_p = sched["alphas"][i], sched["alphas"][i + 1]
        return ddim_step_vpred(out, x, a_t, a_p, self.noise_level * noise_mult, prev_sample=prev_sample,
                               mask=mask, deterministic=deterministic, noise=noise)

    def step_value(self, sched: dict, i: int, B: int) -> torch.Tensor:
        key = "sigmas" if self.kind == "flow" else "timesteps"
        return sched[key][i].to(self.device).expand(B)

    # ---- sampling ------------------------------------------------------------
    @torch.no_grad()
    def rollout(
        self,
        cond: Cond,
        generators: list[torch.Generator] | None = None,
        shared_init: torch.Generator | None = None,
        deterministic: bool = False,
        noise_mult: float = 1.0,
        guidance_scale: float | None = None,
        num_steps: int | None = None,
        keep_latents: bool = True,
    ) -> Trajectory:
        """Sample B videos.  Each sibling uses its own generator for x_T and for every step
        (Section 4.3); ``shared_init`` ties only x_T across the batch (Table S6 control)."""
        S = num_steps or self.num_steps
        sched = self.schedule(S)
        B = cond.batch_size
        shape = (B, *cond.latent_shape)
        if shared_init is not None:
            x = _randn(shape[1:], shared_init, self.device).unsqueeze(0).expand(shape).clone()
        elif generators is not None:
            x = torch.stack([_randn(shape[1:], g, self.device) for g in generators])
        else:
            x = _randn(shape, None, self.device)
        x = x * float(sched.get("init_sigma", 1.0))
        xs, logps = [x] if keep_latents else [], []
        for i in range(S):
            sv = self.step_value(sched, i, B)
            out = self.model_output(x, sv, cond, guidance_scale)
            noise = None
            if not deterministic:
                noise = (torch.stack([_randn(shape[1:], g, self.device) for g in generators])
                         if generators is not None else _randn(shape, None, self.device))
            x, logp, _, _ = self._step(out, x, i, sched, noise=noise, deterministic=deterministic,
                                       noise_mult=noise_mult, cond=cond)
            logps.append(logp)
            if keep_latents:
                xs.append(x)
        final = self.model_input(x, cond)
        lat = torch.stack(xs, 1) if keep_latents else final.unsqueeze(1)
        return Trajectory(latents=lat, log_probs=torch.stack(logps, 1), cond=cond, num_steps=S, final=final)

    # ---- pathwise-gradient rollout (PISA-ORO backpropagates through the sampler) ----
    def rollout_with_grad(self, cond: Cond, generators: list[torch.Generator], grad_steps: int | None = None,
                          beta_kl: float = 0.0):
        """Same stochastic sampler, but the last ``grad_steps`` transitions keep the graph
        (x_{i+1} = mean_theta(x_i) + std * eps).  Returns (final latents, summed KL to reference)."""
        S = self.num_steps
        sched = self.schedule(S)
        grad_steps = S if grad_steps in (None, "all") else int(grad_steps)
        B = cond.batch_size
        shape = (B, *cond.latent_shape)
        x = torch.stack([_randn(shape[1:], g, self.device) for g in generators]) * float(sched.get("init_sigma", 1.0))
        kl_total = x.new_zeros(B)
        for i in range(S):
            noise = torch.stack([_randn(shape[1:], g, self.device) for g in generators])
            sv = self.step_value(sched, i, B)
            if i < S - grad_steps:
                with torch.no_grad():
                    out = self.model_output(x, sv, cond)
                    x, _, _, _ = self._step(out, x, i, sched, noise=noise, cond=cond)
                continue
            out = self.model_output(x, sv, cond)
            _, _, mean, std = self._step(out, x, i, sched, prev_sample=x.detach(), cond=cond)
            if beta_kl > 0:
                with torch.no_grad(), self.reference():
                    out_ref = self.model_output(x, sv, cond)
                    _, _, mean_ref, _ = self._step(out_ref, x, i, sched, prev_sample=x.detach(), cond=cond)
                kl_total = kl_total + kl_gaussian_same_std(mean, mean_ref, std, cond.gen_mask)
            m = cond.gen_mask.to(mean.dtype)
            x = m * (mean + std * noise) + (1 - m) * x.detach()
        return self.model_input(x, cond), kl_total

    # ---- training: recompute transition log-probs under the current policy -----
    def transition_logprob(self, latents: torch.Tensor, i: int, cond: Cond, with_ref_kl: bool = True,
                           guidance_scale: float | None = None, noise_mult: float = 1.0):
        """log pi_theta(x_{i+1} | x_i) with grad, and KL(pi_theta || pi_ref) of that transition."""
        S = latents.shape[1] - 1
        sched = self.schedule(S)
        x_i = latents[:, i].to(self.device).float()
        x_next = latents[:, i + 1].to(self.device).float()
        sv = self.step_value(sched, i, x_i.shape[0])
        out = self.model_output(x_i, sv, cond, guidance_scale)
        _, logp, mean, std = self._step(out, x_i, i, sched, prev_sample=x_next, noise_mult=noise_mult, cond=cond)
        kl = None
        if with_ref_kl:
            with torch.no_grad(), self.reference():
                out_ref = self.model_output(x_i, sv, cond, guidance_scale)
                _, _, mean_ref, _ = self._step(out_ref, x_i, i, sched, prev_sample=x_next, noise_mult=noise_mult, cond=cond)
            kl = kl_gaussian_same_std(mean, mean_ref, std, cond.gen_mask)
        return logp, kl

    # ---- supervised losses ----------------------------------------------------
    def denoising_loss(self, x0: torch.Tensor, cond: Cond, t_unit: torch.Tensor, noise: torch.Tensor,
                       reduce: bool = True, use_reference: bool = False, region_mask: torch.Tensor | None = None):
        """Masked MSE of the model output at noise level t_unit in (0, 1).

        Flow models: sigma = t_unit, target v = eps - x0.
        V-prediction: t = t_unit * (T-1), target v = sqrt(a) eps - sqrt(1-a) x0.
        ``region_mask`` (broadcastable) restricts the loss further, e.g. DynamicsBoost's
        continuation region.
        """
        B = x0.shape[0]
        view = (B,) + (1,) * (x0.ndim - 1)
        x0 = x0.float()
        if self.kind == "flow":
            s = t_unit.view(view).float().to(self.device)
            xt = (1 - s) * x0 + s * noise
            target = noise - x0
            sv = t_unit.to(self.device).float()
        else:
            alphas = self.schedule(self.num_steps)["all_alphas"].to(self.device)
            tt = (t_unit * (len(alphas) - 1)).round().long().clamp(0, len(alphas) - 1).to(self.device)
            a = alphas[tt].view(view).float()
            xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
            target = a.sqrt() * noise - (1 - a).sqrt() * x0
            sv = tt
        ctx = self.reference() if use_reference else contextlib.nullcontext()
        with ctx:
            pred = self.model_output(xt, sv, cond, guidance_scale=1.0)
        err = (pred - target) ** 2
        m = cond.gen_mask.to(err.dtype).expand_as(err)
        if region_mask is not None:
            m = m * region_mask.to(err.dtype).expand_as(err)
        per = (err * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)
        return per.mean() if reduce else per

    # ---- frozen-generator features for EBFT -----------------------------------
    @torch.no_grad()
    def features(self, x0: torch.Tensor, cond: Cond, sigma: float = 0.3, seed: int = 1234) -> torch.Tensor:
        """Mean-pooled hidden state of the middle block of the FROZEN generator (EBFT)."""
        blocks = self._blocks()
        mid = blocks[len(blocks) // 2]
        store = {}

        def hook(_m, _i, o):
            store["h"] = o[0] if isinstance(o, tuple) else o

        handle = mid.register_forward_hook(hook)
        try:
            g = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(x0.shape, generator=g, device=self.device, dtype=torch.float32)
            t = torch.full((x0.shape[0],), sigma, device=self.device)
            self.denoising_loss(x0, cond, t, noise, use_reference=True)
        finally:
            handle.remove()
        h = store["h"].float()
        feat = h.mean(dim=1) if h.ndim == 3 else h.flatten(2).mean(-1)
        return torch.nn.functional.normalize(feat, dim=-1)

    def _blocks(self):
        m = self._unwrap()
        for attr in ("base_model", "model"):
            if hasattr(m, "transformer_blocks") or hasattr(m, "blocks"):
                break
            m = getattr(m, attr, m)
        for name in ("transformer_blocks", "blocks"):
            if hasattr(m, name):
                return getattr(m, name)
        raise AttributeError("transformer has no block list")

    # ---- convenience -----------------------------------------------------------
    @torch.no_grad()
    def generate(self, hist: HistoryBatch, n: int, seed: int | str, deterministic: bool = False,
                 noise_mult: float = 1.0, guidance_scale: float | None = None, shared_init: bool = False,
                 decode: bool = True, tag: str = "eval"):
        """n videos per history with reproducible per-sibling generators (all evaluators)."""
        cond = self.encode(hist).repeat_interleave(n)
        gens = [seeded_generator(self.device, tag, seed, hid, k) for hid in hist.ids for k in range(n)]
        shared = seeded_generator(self.device, tag + "-shared", seed, hist.ids[0]) if shared_init else None
        traj = self.rollout(cond, generators=gens, shared_init=shared, deterministic=deterministic,
                            noise_mult=noise_mult, guidance_scale=guidance_scale, keep_latents=False)
        return self.decode(traj.final) if decode else traj.final


def latents_to_uint8(video: torch.Tensor) -> torch.Tensor:
    """[B, 3, T, H, W] in [-1, 1] -> [B, T, H, W, 3] uint8 (on CPU)."""
    v = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return v.permute(0, 2, 3, 4, 1).cpu()
