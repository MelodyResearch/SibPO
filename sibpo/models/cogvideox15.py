"""CogVideoX1.5-5B-I2V adapter (zai-org/CogVideoX1.5-5B-I2V, formerly THUDM/...).

A v-prediction DDPM model, so the stochastic sampler is DDIM(eta) with Gaussian
transitions (``samplers.ddim_step_vpred``) on the schedule of
``CogVideoXDDIMScheduler`` (trailing spacing, zero-terminal-SNR alphas).

Mirrors ``CogVideoXImageToVideoPipeline`` for 1.5 (patch_size_t = 2):
* 25 frames -> 7 latent frames, padded to 8 by adding 4 pixel frames
  (``additional_frames = 1``); the first latent frame is dropped before decoding.
* the image latent is channel-concatenated: image_latents = [img, 0 x 7].
* ofs embedding 2.0, 3D RoPE with grid_type='slice', CFG uncond + w (cond - uncond), w = 6.
A Video2World prefix of k latent frames fills the first k slots of image_latents.
Latents are frames-first: [B, F, C, h, w].
"""
from __future__ import annotations

import torch

from .base import Cond, HistoryBatch, WorldModel, latents_to_uint8
from .text_cache import PromptCache


class CogVideoX15(WorldModel):
    kind = "vpred"
    name = "cogvideox15_5b_i2v"

    def __init__(self, cfg: dict, device, dtype=torch.bfloat16):
        super().__init__(cfg, device, dtype)
        self.guidance_scale = float(cfg.get("guidance_scale", 6.0))
        self.noise_level = float(cfg.get("noise_level", 0.8))     # DDIM eta
        if cfg.get("tiny"):
            self._build_tiny()
        else:
            self._load(cfg)
        self.vae_t = int(self.vae.config.temporal_compression_ratio)
        self.vae_s = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.scaling = float(self.vae.config.scaling_factor)
        self.invert_scale = bool(getattr(self.vae.config, "invert_scale_latents", False))
        tc = self._unwrap().config
        self.patch_t = tc.patch_size_t
        self.patch = tc.patch_size
        self.lat_c = tc.in_channels // 2
        self._rope = {}
        self.neg_prompt = cfg.get("negative_prompt", "")

    def _load(self, cfg):
        from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXTransformer3DModel
        from transformers import T5EncoderModel, T5Tokenizer

        path = cfg["pretrained"]
        self.transformer = CogVideoXTransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=self.dtype).to(self.device)
        self.vae = AutoencoderKLCogVideoX.from_pretrained(path, subfolder="vae", torch_dtype=self.dtype).to(self.device)
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        self.scheduler = CogVideoXDDIMScheduler.from_pretrained(path, subfolder="scheduler")
        self.vae.requires_grad_(False)
        if cfg.get("precomputed_prompt_cache"):
            cache_map = torch.load(cfg["precomputed_prompt_cache"], map_location="cpu", weights_only=False)
            _def_emb = next(iter(cache_map.values()))
            self.prompts = lambda ps: torch.stack([cache_map.get(p, _def_emb) for p in ps]).to(self.device, self.dtype)
        else:
            self.tokenizer = T5Tokenizer.from_pretrained(path, subfolder="tokenizer")
            self.text_encoder = T5EncoderModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device)
            self.text_encoder.requires_grad_(False)
            self.prompts = PromptCache(self._encode_prompts, [self.text_encoder], self.device,
                                       offload=bool(cfg.get("offload_text_encoder", False)))

    def _build_tiny(self):
        from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXTransformer3DModel

        self.transformer = CogVideoXTransformer3DModel(
            num_attention_heads=2, attention_head_dim=16, in_channels=32, out_channels=16, time_embed_dim=16,
            ofs_embed_dim=16, text_embed_dim=32, num_layers=2, sample_width=56, sample_height=32, sample_frames=25,
            patch_size=2, patch_size_t=2, max_text_seq_length=8, use_rotary_positional_embeddings=True,
        ).to(self.device, self.dtype)
        self.vae = AutoencoderKLCogVideoX(block_out_channels=(8, 8, 8, 8), layers_per_block=1, norm_num_groups=4,
                                          latent_channels=16).to(self.device)
        self.scheduler = CogVideoXDDIMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012,
                                                clip_sample=False, prediction_type="v_prediction",
                                                rescale_betas_zero_snr=True, set_alpha_to_one=True,
                                                snr_shift_scale=1.0, timestep_spacing="trailing")
        from .cosmos25 import _hash_embed
        self.prompts = lambda ps: _hash_embed(ps, 8, 32, self.device)

    @torch.no_grad()
    def _encode_prompts(self, prompts):
        t = self.tokenizer(prompts, padding="max_length", max_length=226, truncation=True,
                           add_special_tokens=True, return_tensors="pt")
        return self.text_encoder(t.input_ids.to(self.device))[0].to(self.dtype)

    # ------------------------------------------------------------------ latents
    @property
    def additional(self) -> int:
        """Latent frames added so the count is divisible by patch_size_t (dropped before decoding)."""
        lat = (self.num_frames - 1) // self.vae_t + 1
        return 0 if self.patch_t is None or lat % self.patch_t == 0 else self.patch_t - lat % self.patch_t

    @property
    def F(self) -> int:
        return (self.num_frames - 1) // self.vae_t + 1 + self.additional

    def latent_shape(self):
        return (self.F, self.lat_c, self.height // self.vae_s, self.width // self.vae_s)

    def _scale_image_latent(self, z):
        return z / self.scaling if self.invert_scale else z * self.scaling

    @torch.no_grad()
    def encode_video(self, video):
        """[B, T, 3, H, W] -> [B, F, C, h, w]; the padded slot 0 duplicates latent frame 0."""
        x = video.permute(0, 2, 1, 3, 4).to(self.device, self.vae.dtype)
        z = self.vae.encode(x).latent_dist.mode().float() * self.scaling
        z = z.permute(0, 2, 1, 3, 4)
        if self.additional:
            z = torch.cat([z[:, :1].repeat(1, self.additional, 1, 1, 1), z], 1)
        return z

    def decode_float(self, latents):
        z = latents[:, self.additional:].float().permute(0, 2, 1, 3, 4) / self.scaling
        return torch.cat([self.vae.decode(z[i:i + 1].to(self.vae.dtype)).sample.float() for i in range(z.shape[0])])

    @torch.no_grad()
    def decode(self, latents):
        return latents_to_uint8(self.decode_float(latents))

    @torch.no_grad()
    def encode(self, hist: HistoryBatch) -> Cond:
        P, k = len(hist.ids), hist.num_cond_latent_frames
        n_pix = self.vae_t * (k - 1) + 1
        x = hist.frames[:, -n_pix:].permute(0, 2, 1, 3, 4).to(self.device, self.vae.dtype)
        z = self._scale_image_latent(self.vae.encode(x).latent_dist.mode().float()).permute(0, 2, 1, 3, 4)
        shape = self.latent_shape()
        img_lat = torch.zeros((P, *shape), device=self.device)
        img_lat[:, :k] = z[:, :k]
        pe = self.prompts(hist.prompts)
        ne = self.prompts([self.neg_prompt] * P) if self.guidance_scale > 1 else None
        gen_mask = torch.ones((1, 1, 1, 1, 1), device=self.device)
        return Cond(pe, ne, img_lat, gen_mask, shape, extra=self._rotary())

    def model_input(self, x, cond):
        return x                                   # conditioning enters through channel concat

    def _rotary(self):
        key = (self.height, self.width, self.F)
        if key not in self._rope:
            from diffusers.models.embeddings import get_3d_rotary_pos_embed

            tc = self._unwrap().config
            gh = self.height // (self.vae_s * self.patch)
            gw = self.width // (self.vae_s * self.patch)
            base_w, base_h = tc.sample_width // self.patch, tc.sample_height // self.patch
            if self.patch_t is None:
                from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid
                crops = get_resize_crop_region_for_grid((gh, gw), base_w, base_h)
                cos, sin = get_3d_rotary_pos_embed(tc.attention_head_dim, crops, (gh, gw), self.F, device=self.device)
            else:
                cos, sin = get_3d_rotary_pos_embed(tc.attention_head_dim, None, (gh, gw),
                                                   (self.F + self.patch_t - 1) // self.patch_t,
                                                   grid_type="slice", max_size=(base_h, base_w), device=self.device)
            self._rope[key] = {"rotary": (cos, sin)}
        return self._rope[key]

    def _make_schedule(self, num_steps):
        import copy
        s = copy.deepcopy(self.scheduler)
        s.set_timesteps(num_steps)
        acp = s.alphas_cumprod.float()
        ts = s.timesteps.long().cpu()
        alphas = [acp[t] for t in ts]
        alphas.append(torch.as_tensor(s.final_alpha_cumprod, dtype=torch.float32))
        alphas = torch.stack(alphas)
        # DDIM(eta) variance per transition; the last step to alpha = 1 is deterministic and is
        # excluded from the policy gradient (its Gaussian log-prob is degenerate).
        a_t, a_p = alphas[:-1], alphas[1:]
        var = (1 - a_p) / (1 - a_t).clamp_min(1e-8) * (1 - a_t / a_p.clamp_min(1e-8))
        trainable = (var * self.noise_level**2 > 1e-6).tolist()
        return {"timesteps": ts, "alphas": alphas, "all_alphas": acp, "trainable": trainable,
                "init_sigma": float(s.init_noise_sigma)}

    def _denoiser(self, x, step_value, cond, prompt_embeds):
        B = x.shape[0]
        hidden = torch.cat([x, cond.cond_latents.to(x.dtype)], dim=2)
        tc = self._unwrap().config
        ofs = None if tc.ofs_embed_dim is None else x.new_full((1,), 2.0)
        rope = self._rotary()["rotary"] if tc.use_rotary_positional_embeddings else None
        return self.transformer(hidden_states=hidden, encoder_hidden_states=prompt_embeds.to(self.dtype),
                                timestep=step_value.long().expand(B), ofs=ofs, image_rotary_emb=rope,
                                return_dict=False)[0]
