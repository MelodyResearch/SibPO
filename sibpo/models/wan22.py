"""Wan2.2-TI2V-5B adapter (Wan-AI/Wan2.2-TI2V-5B-Diffusers, Apache-2.0).

Mirrors ``WanImageToVideoPipeline`` with ``expand_timesteps=True`` (the 5B TI2V
model): the image latent replaces the first latent frame and the per-token
timestep is zero on conditioning tokens.  Video2World prefixes simply zero more
latent frames of the mask.  Wan2.2 VAE: 48 channels, 16x16x4 compression;
256 x 448 x 25 frames -> 48 x 7 x 16 x 28 latents, 7 x 8 x 14 tokens.
"""
from __future__ import annotations

import re

import torch

from .base import Cond, HistoryBatch, WorldModel, latents_to_uint8
from .text_cache import PromptCache

# the negative prompt shipped with the official Wan2.2 configs
WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
    "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


class Wan22TI2V(WorldModel):
    kind = "flow"
    name = "wan22_ti2v_5b"

    def __init__(self, cfg: dict, device, dtype=torch.bfloat16):
        super().__init__(cfg, device, dtype)
        self.guidance_scale = float(cfg.get("guidance_scale", 5.0))
        if cfg.get("tiny"):
            self._build_tiny()
        else:
            self._load(cfg)
        vc = self.vae.config
        self.vae_t = getattr(vc, "scale_factor_temporal", 4) or 4
        base_s = int(getattr(vc, "scale_factor_spatial", None) or (2 ** len(vc.temperal_downsample)))
        vae_patch = int(getattr(vc, "patch_size", None) or (2 if int(getattr(vc, "z_dim", 16)) == 48 and base_s == 8 else 1))
        self.vae_s = base_s * (vae_patch if base_s == 8 else 1)
        self.z = vc.z_dim
        self.lat_mean = torch.tensor(vc.latents_mean).view(1, self.z, 1, 1, 1).float().to(self.device)
        self.lat_std = torch.tensor(vc.latents_std).view(1, self.z, 1, 1, 1).float().to(self.device)
        self.patch = self._unwrap().config.patch_size if self.transformer is not None else (1, 2, 2)
        self.num_train_timesteps = int(getattr(self.scheduler.config, "num_train_timesteps", 1000))
        self.neg_prompt = cfg.get("negative_prompt", WAN_NEGATIVE_PROMPT)

    def _load(self, cfg):
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
        from transformers import AutoTokenizer, UMT5EncoderModel

        path = cfg["pretrained"]
        self.transformer = WanTransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=self.dtype).to(self.device)
        self.vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32).to(self.device)
        self.scheduler = UniPCMultistepScheduler.from_pretrained(path, subfolder="scheduler")
        if cfg.get("flow_shift") is not None:
            self.scheduler = UniPCMultistepScheduler.from_config(self.scheduler.config, flow_shift=float(cfg["flow_shift"]))
        self.vae.requires_grad_(False)
        if cfg.get("precomputed_prompt_cache"):
            cache_map = torch.load(cfg["precomputed_prompt_cache"], map_location="cpu", weights_only=False)
            _def_emb = next(iter(cache_map.values()))
            self.prompts = lambda ps: torch.stack([cache_map.get(p, _def_emb) for p in ps]).to(self.device, self.dtype)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
            self.text_encoder = UMT5EncoderModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device)
            self.text_encoder.requires_grad_(False)
            self.prompts = PromptCache(self._encode_prompts, [self.text_encoder], self.device,
                                       offload=bool(cfg.get("offload_text_encoder", False)))

    def _build_tiny(self):
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel

        self.transformer = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=16, in_channels=16,
                                                 out_channels=16, text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2,
                                                 rope_max_seq_len=64).to(self.device, self.dtype)
        self.vae = AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).to(self.device)
        self.scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0)
        from .cosmos25 import _hash_embed
        self.prompts = lambda ps: _hash_embed(ps, 8, 32, self.device)

    @torch.no_grad()
    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        """WanPipeline._get_t5_prompt_embeds (max_sequence_length = 512)."""
        prompts = [re.sub(r"\s+", " ", p).strip() for p in prompts]
        t = self.tokenizer(prompts, padding="max_length", max_length=512, truncation=True,
                           add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        ids, mask = t.input_ids.to(self.device), t.attention_mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        emb = self.text_encoder(ids, mask).last_hidden_state.to(self.dtype)
        emb = [u[:v] for u, v in zip(emb, seq_lens)]
        return torch.stack([torch.cat([u, u.new_zeros(512 - u.size(0), u.size(1))]) for u in emb])

    def latent_shape(self, n_frames=None):
        T = ((n_frames or self.num_frames) - 1) // self.vae_t + 1
        return (self.z, T, self.height // self.vae_s, self.width // self.vae_s)

    @torch.no_grad()
    def encode_video(self, video):
        x = video.permute(0, 2, 1, 3, 4).to(self.device, torch.float32)
        lat = self.vae.encode(x).latent_dist.mode()
        return (lat.float() - self.lat_mean) / self.lat_std

    def decode_float(self, latents):
        x = latents.float() * self.lat_std + self.lat_mean
        return torch.cat([self.vae.decode(x[i:i + 1], return_dict=False)[0] for i in range(x.shape[0])])

    @torch.no_grad()
    def decode(self, latents):
        return latents_to_uint8(self.decode_float(latents))

    @torch.no_grad()
    def encode(self, hist: HistoryBatch) -> Cond:
        P, k = len(hist.ids), hist.num_cond_latent_frames
        n_pix = self.vae_t * (k - 1) + 1
        cond_lat = self.encode_video(hist.frames[:, -n_pix:])
        shape = self.latent_shape()
        full = torch.zeros((P, *shape), device=self.device)
        full[:, :, :k] = cond_lat[:, :, :k]
        gen_mask = torch.ones((1, 1, *shape[1:]), device=self.device)
        gen_mask[:, :, :k] = 0
        pe = self.prompts(hist.prompts)
        ne = self.prompts([self.neg_prompt] * P) if self.guidance_scale > 1 else None
        return Cond(pe, ne, full, gen_mask, shape)

    def _make_schedule(self, num_steps):
        import copy
        s = copy.deepcopy(self.scheduler)
        s.set_timesteps(num_steps)
        return {"sigmas": s.sigmas.float().cpu()}

    def _denoiser(self, x, step_value, cond, prompt_embeds):
        B = x.shape[0]
        p_t, p_h, p_w = self.patch
        gm = cond.gen_mask[0, 0] if cond.gen_mask.shape[0] == 1 else None
        t = step_value.float().view(B, 1) * self.num_train_timesteps
        if gm is not None:
            tok = gm[::p_t, ::p_h, ::p_w].flatten().to(t.dtype)       # 0 on conditioning tokens
            timestep = tok.unsqueeze(0) * t                              # [B, seq_len]
        else:
            tok = cond.gen_mask[:, 0, ::p_t, ::p_h, ::p_w].flatten(1).to(t.dtype)
            timestep = tok * t
        return self.transformer(hidden_states=x, timestep=timestep, encoder_hidden_states=prompt_embeds.to(self.dtype),
                                return_dict=False)[0]
