"""Cosmos-Predict2.5 (2B / 14B) adapter, Image2World / Video2World.

Weights:
  2B : nvidia/Cosmos-Predict2.5-2B (revision="diffusers/base/post-trained")
       or converted local/mirror Diffusers pipeline (Cosmos2_5_PredictBasePipeline /
       Cosmos-2.5-Predict-Base-2B state-dict layout).
  14B: nvidia/Cosmos-Predict2.5-14B -> converted via convert_cosmos_to_diffusers.py.

Mirrors ``diffusers.Cosmos2_5_PredictBasePipeline``:
* Wan2.1 VAE (8x spatial, 4x temporal), 16 latent channels, normalised with
  latents_mean / latents_std.
* the transformer takes the condition mask as an extra channel and per-frame
  timesteps: conditioning frames get ``conditional_frame_timestep`` = 1e-4.
* CFG is ``pos + w (pos - neg)`` with w = 7 and the default negative prompt.
* the UniPC flow schedule (karras sigmas, sigma_max = 200) defines the 10 sigmas
  that the stochastic Flow-GRPO sampler walks through.
"""
from __future__ import annotations

from pathlib import Path
import torch

from .base import Cond, HistoryBatch, WorldModel, latents_to_uint8
from .text_cache import PromptCache

DEFAULT_NEGATIVE_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
    "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
    "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, "
    "jerky movements, low frame rate, artifacting, color banding, unnatural transitions, outdated special effects, "
    "fake elements, unconvincing visuals, poorly edited content, jump cuts, visual noise, and flickering. "
    "Overall, the video is of poor quality."
)

_COSMOS25_RENAME = {
    "t_embedder.1": "time_embed.t_embedder",
    "t_embedding_norm": "time_embed.norm",
    "blocks": "transformer_blocks",
    "adaln_modulation_self_attn.1": "norm1.linear_1",
    "adaln_modulation_self_attn.2": "norm1.linear_2",
    "adaln_modulation_cross_attn.1": "norm2.linear_1",
    "adaln_modulation_cross_attn.2": "norm2.linear_2",
    "adaln_modulation_mlp.1": "norm3.linear_1",
    "adaln_modulation_mlp.2": "norm3.linear_2",
    "self_attn": "attn1",
    "cross_attn": "attn2",
    "q_proj": "to_q",
    "k_proj": "to_k",
    "v_proj": "to_v",
    "output_proj": "to_out.0",
    "q_norm": "norm_q",
    "k_norm": "norm_k",
    "mlp.layer1": "ff.net.0.proj",
    "mlp.layer2": "ff.net.2",
    "x_embedder.proj.1": "patch_embed.proj",
    "final_layer.adaln_modulation.1": "norm_out.linear_1",
    "final_layer.adaln_modulation.2": "norm_out.linear_2",
    "final_layer.linear": "proj_out",
}

_COSMOS25_DROP_SUBSTR = (
    "accum_video_sample_counter",
    "accum_image_sample_counter",
    "accum_iteration",
    "accum_train_in_hours",
    "pos_embedder.seq",
    "pos_embedder.dim_spatial_range",
    "pos_embedder.dim_temporal_range",
    "_extra_state",
)


def convert_cosmos25_raw_state_dict(raw_sd: dict) -> dict:
    """Convert raw Cosmos-2.5 `net.blocks.*` state dict into `CosmosTransformer3DModel` keys."""
    out = {}
    for k, v in raw_sd.items():
        if any(s in k for s in _COSMOS25_DROP_SUBSTR):
            continue
        nk = k.removeprefix("net.") if k.startswith("net.") else k
        for old_s, new_s in _COSMOS25_RENAME.items():
            nk = nk.replace(old_s, new_s)
        out[nk] = v
    return out


class Cosmos25(WorldModel):
    kind = "flow"
    name = "cosmos25"

    def __init__(self, cfg: dict, device, dtype=torch.bfloat16):
        super().__init__(cfg, device, dtype)
        self.guidance_scale = float(cfg.get("guidance_scale", 7.0))
        self.cond_frame_timestep = float(cfg.get("conditional_frame_timestep", 1e-4))
        if cfg.get("tiny"):
            self._build_tiny()
        else:
            self._load(cfg)
        self.vae_t = 2 ** sum(self.vae.config.temperal_downsample)
        self.vae_s = 2 ** len(self.vae.config.temperal_downsample)
        z = self.vae.config.z_dim
        self.lat_mean = torch.tensor(self.vae.config.latents_mean).view(1, z, 1, 1, 1).float().to(self.device)
        self.lat_std = torch.tensor(self.vae.config.latents_std).view(1, z, 1, 1, 1).float().to(self.device)
        self.neg_prompt = cfg.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)

    def _load(self, cfg):
        from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, UniPCMultistepScheduler
        from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

        path, rev = cfg["pretrained"], cfg.get("revision")
        local_p = Path(path)
        raw_st = local_p / "transformer" / "cosmos2_5_post_trained.safetensors"
        if local_p.exists() and raw_st.exists():
            from safetensors.torch import load_file
            raw_sd = convert_cosmos25_raw_state_dict(load_file(str(raw_st), device="cpu"))
            # Determine in_channels from patch_embed.proj.weight ([2048, in_ch * p_t * p_h * p_w])
            pe_w = raw_sd["patch_embed.proj.weight"]
            in_ch = pe_w.shape[1] // 4  # patch_size=(1,2,2) -> 4
            if in_ch == 18:
                # 16 latent + 1 condition_mask + 1 padding_mask = 18 -> concat_padding_mask=True, in_channels=17
                tr_in_ch, concat_pad = 17, True
            elif in_ch == 17:
                # 16 latent + 1 padding_mask = 17 or 16 latent + 1 condition_mask = 17
                tr_in_ch, concat_pad = 16, True
            else:
                tr_in_ch, concat_pad = in_ch, False
            import inspect as _insp
            cand_kw = dict(
                in_channels=tr_in_ch, out_channels=16, num_attention_heads=16, attention_head_dim=128,
                num_layers=28, mlp_ratio=4.0, text_embed_dim=1024, adaln_lora_dim=256,
                max_size=(128, 240, 240), patch_size=(1, 2, 2), rope_scale=(1.0, 3.0, 3.0),
                concat_padding_mask=concat_pad, extra_pos_embed_type=None,
                use_crossattn_projection=("crossattn_proj.0.weight" in raw_sd),
                crossattn_proj_in_channels=raw_sd["crossattn_proj.0.weight"].shape[1] if "crossattn_proj.0.weight" in raw_sd else 100352,
                encoder_hidden_states_channels=1024,
            )
            valid_p = set(_insp.signature(CosmosTransformer3DModel.__init__).parameters.keys())
            self.transformer = CosmosTransformer3DModel(**{k: v for k, v in cand_kw.items() if k in valid_p})
            self.transformer.load_state_dict(raw_sd, strict=True)
            self.transformer = self.transformer.to(self.device, self.dtype)
            vae_st = local_p / "vae" / "tokenizer.safetensors"
            if vae_st.exists():
                import json
                vc = json.loads((local_p / "vae" / "config.json").read_text())
                vc = {k: v for k, v in vc.items() if not k.startswith("_")}
                self.vae = AutoencoderKLWan(**vc)
                self.vae.load_state_dict(load_file(str(vae_st), device="cpu"), strict=False)
                self.vae = self.vae.to(self.device, torch.float32)
            else:
                self.vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32).to(self.device)
            self.scheduler = UniPCMultistepScheduler(
                use_karras_sigmas=True, use_flow_sigmas=True,
                prediction_type="flow_prediction", sigma_max=200.0, sigma_min=0.01,
            )
        else:
            self.transformer = CosmosTransformer3DModel.from_pretrained(
                path, subfolder="transformer", revision=rev, torch_dtype=self.dtype
            ).to(self.device)
            self.vae = AutoencoderKLWan.from_pretrained(
                path, subfolder="vae", revision=rev, torch_dtype=torch.float32
            ).to(self.device)
            self.scheduler = UniPCMultistepScheduler.from_pretrained(path, subfolder="scheduler", revision=rev)

        self.vae.requires_grad_(False)
        if cfg.get("precomputed_prompt_cache"):
            cache_map = torch.load(cfg["precomputed_prompt_cache"], map_location="cpu", weights_only=False)
            _def_emb = next(iter(cache_map.values()))
            self.prompts = lambda ps: torch.stack([cache_map.get(p, _def_emb) for p in ps]).to(self.device, self.dtype)
        else:
            tok_sub = "text_encoder" if (local_p.exists() and (local_p / "text_encoder" / "tokenizer.json").exists()) else "tokenizer"
            self.tokenizer = AutoTokenizer.from_pretrained(path, subfolder=tok_sub, revision=rev)
            self.text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, subfolder="text_encoder", revision=rev, torch_dtype=self.dtype
            ).to(self.device)
            self.text_encoder.requires_grad_(False)
            self.prompts = PromptCache(
                self._encode_prompts, [self.text_encoder], self.device,
                offload=bool(cfg.get("offload_text_encoder", False)),
            )

    def _build_tiny(self):
        from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, UniPCMultistepScheduler

        self.transformer = CosmosTransformer3DModel(
            in_channels=17, out_channels=16, num_attention_heads=2, attention_head_dim=16, num_layers=2,
            text_embed_dim=32, adaln_lora_dim=8, max_size=(16, 64, 64), extra_pos_embed_type=None,
            encoder_hidden_states_channels=32).to(self.device, self.dtype)
        self.vae = AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).to(self.device)
        self.scheduler = UniPCMultistepScheduler(use_karras_sigmas=True, use_flow_sigmas=True,
                                                 prediction_type="flow_prediction", sigma_max=200.0, sigma_min=0.01)
        self.prompts = lambda ps: _hash_embed(ps, 8, 32, self.device)

    @torch.no_grad()
    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        """Identical to Cosmos2_5_PredictBasePipeline._get_prompt_embeds."""
        ids = []
        for p in prompts:
            conv = [
                {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant who will provide prompts to an image generator."}]},
                {"role": "user", "content": [{"type": "text", "text": p}]},
            ]
            t = self.tokenizer.apply_chat_template(conv, tokenize=True, add_generation_prompt=False, add_vision_id=False,
                                                   max_length=512, truncation=True, padding="max_length")
            t = t["input_ids"] if not isinstance(t, list) and "input_ids" in t else t
            ids.append(torch.LongTensor(t))
        out = self.text_encoder(torch.stack(ids).to(self.device), output_hidden_states=True)
        hs = out.hidden_states
        normed = [(h - h.mean(-1, keepdim=True)) / (h.std(-1, keepdim=True) + 1e-8) for h in hs[1:]]
        return torch.cat(normed, -1).to(self.dtype)

    def latent_shape(self, n_frames: int | None = None):
        T = ((n_frames or self.num_frames) - 1) // self.vae_t + 1
        return (16, T, self.height // self.vae_s, self.width // self.vae_s)

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """[B, T, 3, H, W] in [-1, 1] -> normalised latents."""
        x = video.permute(0, 2, 1, 3, 4).to(self.device, torch.float32)
        lat = self.vae.encode(x).latent_dist.mode()
        return (lat.float() - self.lat_mean) / self.lat_std

    def decode_float(self, latents: torch.Tensor) -> torch.Tensor:
        """Differentiable decode -> [B, 3, T, H, W] in [-1, 1] (ORO rewards backprop through it)."""
        x = latents.float() * self.lat_std + self.lat_mean
        return torch.cat([self.vae.decode(x[i:i + 1], return_dict=False)[0] for i in range(x.shape[0])])

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents_to_uint8(self.decode_float(latents))

    @torch.no_grad()
    def encode(self, hist: HistoryBatch) -> Cond:
        P = len(hist.ids)
        k = hist.num_cond_latent_frames
        n_pix = self.vae_t * (k - 1) + 1
        clip = hist.frames[:, -n_pix:]
        cond_lat = self.encode_video(clip)
        shape = self.latent_shape()
        full = torch.zeros((P, *shape), device=self.device)
        full[:, :, :k] = cond_lat[:, :, :k]
        gen_mask = torch.ones((1, 1, shape[1], 1, 1), device=self.device)
        gen_mask[:, :, :k] = 0
        pe = self.prompts(hist.prompts)
        ne = self.prompts([self.neg_prompt] * P) if self.guidance_scale > 1 else None
        return Cond(pe, ne, full, gen_mask, shape,
                    extra={"padding_mask": torch.zeros(1, 1, self.height, self.width, device=self.device, dtype=self.dtype)})

    def _make_schedule(self, num_steps: int) -> dict:
        import copy
        s = copy.deepcopy(self.scheduler)
        s.set_timesteps(num_steps)
        return {"sigmas": s.sigmas.float().cpu()}

    def _denoiser(self, x, step_value, cond, prompt_embeds):
        B = x.shape[0]
        gm = cond.gen_mask.to(self.dtype)
        sigma = step_value.view(B, 1, 1, 1, 1).to(self.dtype)
        in_t = (1 - gm) * self.cond_frame_timestep + gm * sigma
        tr_cfg = self._unwrap().config
        cmask = (1 - gm).expand(B, 1, *x.shape[2:]).to(self.dtype) if tr_cfg.in_channels >= 17 else None
        kw = dict(
            hidden_states=x,
            timestep=in_t.expand(B, 1, x.shape[2], 1, 1) if cmask is not None else step_value.to(self.dtype),
            encoder_hidden_states=prompt_embeds.to(self.dtype),
            padding_mask=cond.extra["padding_mask"],
            return_dict=False,
        )
        if cmask is not None:
            kw["condition_mask"] = cmask
        return self.transformer(**kw)[0]

    def _combine_cfg(self, pos, neg, w):
        return pos + w * (pos - neg)


def _hash_embed(prompts, L, D, device):
    """Deterministic fake text embeddings for tiny smoke tests."""
    out = []
    for p in prompts:
        g = torch.Generator().manual_seed(abs(hash(p)) % (2**31))
        out.append(torch.randn(L, D, generator=g))
    return torch.stack(out).to(device)
