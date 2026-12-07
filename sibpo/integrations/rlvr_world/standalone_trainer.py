"""Standalone PyTorch post-trainer for autoregressive iVideoGPT (LlamaForCausalLM) on RT-1.

Runs all Table S3 RL methods (`sibpo`, `sibpo_m0`, `sibpo_l1lpips`, `rlvr_world`, `diverse_grpo`,
`dph_rl`) on real tokenized RT-1 robot trajectories decoded via `CompressiveVQModelFSQ`, saving a
standard HuggingFace `safetensors` checkpoint directory (`model.safetensors`, `config.json`,
`generation_config.json`, `trainer_state.json`) and `log.jsonl`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ...core.advantages import RunningScale, compute_advantages, preset
from ...core.kernels import gaussian_kernel
from ...core.optimization import (
    ParamEMA,
    dual_clip_ppo_loss,
    entropy_token_weights,
    multiscale_characteristic_kernel,
    polynomial_order_weights,
    schulman_k3_kl,
    warmup_cosine_lr_scale,
)
from .token_dpo import ACTION_DIM, TOKENS_PER_FRAME, VISUAL_TOKEN_NUM, _import_rlvr


@torch.no_grad()
def rollout_siblings_kv(
    model,
    ctx_ids: torch.Tensor,
    act_ids: torch.Tensor,
    G: int,
    tokens_per_frame: int = TOKENS_PER_FRAME,
    n_frames: int = 7,
    top_k: int = 100,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Share encoded history prefix across G siblings and sample all future visual tokens independently."""
    P = ctx_ids.shape[0]
    ids = ctx_ids.repeat_interleave(G, dim=0)
    acts = act_ids.repeat_interleave(G, dim=0)
    for f in range(n_frames):
        out = model.generate(
            input_ids=ids,
            max_new_tokens=tokens_per_frame,
            min_new_tokens=tokens_per_frame,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            pad_token_id=0,
            use_cache=True,
        )
        # Clamp generated tokens to valid visual vocabulary [0, VISUAL_TOKEN_NUM - 1]
        vis_tok = out[:, -tokens_per_frame:].clamp(0, VISUAL_TOKEN_NUM - 1)
        ids = torch.cat([ids, vis_tok, acts[:, f]], dim=1)
    return ids


def visual_token_logprobs_and_logits(
    model,
    full_seq: torch.Tensor,
    ctx_len: int,
    n_frames: int = 7,
    tokens_per_frame: int = TOKENS_PER_FRAME,
    action_dim: int = ACTION_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-token log-probabilities [B, n_frames * tokens_per_frame] ONLY on generated visual tokens
    (masking out interleaved ground-truth action tokens!)."""
    tpf = tokens_per_frame + action_dim
    logits_all = model(input_ids=full_seq[:, :-1]).logits[:, ctx_len - 1 : ctx_len - 1 + n_frames * tpf]
    targets_all = full_seq[:, ctx_len : ctx_len + n_frames * tpf]
    B = full_seq.shape[0]
    logits_vis = logits_all.view(B, n_frames, tpf, -1)[:, :, :tokens_per_frame, :].reshape(B, n_frames * tokens_per_frame, -1)
    targets_vis = targets_all.view(B, n_frames, tpf)[:, :, :tokens_per_frame].reshape(B, n_frames * tokens_per_frame)
    logp = F.log_softmax(logits_vis.float(), dim=-1).gather(-1, targets_vis.unsqueeze(-1)).squeeze(-1)
    return logp, logits_vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr_root", default="third_party/RLVR-World")
    ap.add_argument("--base", default="thuml/rt1-world-model-multi-step-base")
    ap.add_argument("--tokenizer", default="thuml/rt1-compressive-tokenizer")
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--method", choices=["sibpo", "sibpo_m0", "sibpo_l1lpips", "rlvr_world", "diverse_grpo", "dph_rl"], default="sibpo")
    ap.add_argument("--sigma_file", default="")
    ap.add_argument("--presample_file", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run_id", default="IVG/sibpo/rt1/G8/u150/s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--n_frames", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl_coef", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.992)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    Proc = _import_rlvr(a.rlvr_root)
    from ivideogpt.ctx_tokenizer import CompressiveVQModelFSQ
    from ivideogpt.data import DATASET_NAMED_MIXES, SimpleRoboticDataLoaderv2

    vq = CompressiveVQModelFSQ.from_pretrained(a.tokenizer).to(device).eval()
    vq.requires_grad_(False)
    actor = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16).to(device)
    ref = copy.deepcopy(actor).eval().requires_grad_(False)
    opt = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=0.01)
    ema = ParamEMA(actor.parameters(), decay=a.ema_decay) if ("sibpo" in a.method and a.ema_decay > 0) else None
    rs = RunningScale(momentum=0.9, debiased=True, winsor_quantile=0.98)

    lpips_fn = None
    if a.method in ("sibpo_l1lpips", "rlvr_world", "sibpo"):
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        lpips_fn.requires_grad_(False)

    act_ranges = os.path.join(a.rlvr_root, "vid_wm/ivideogpt/configs/vgpt/frac_action_ranges.pth")
    proc = Proc(argparse.Namespace(visual_token_num=VISUAL_TOKEN_NUM, action_bins=256,
                                   tokenizer_micro_batch_size=8, action_ranges_path=act_ranges), vq)
    loader = SimpleRoboticDataLoaderv2(
        parent_dir=a.dataset_path, datasets=DATASET_NAMED_MIXES["frac"], batch_size=a.P,
        num_workers=2, train=True, maxsize=None, image_size=[256, 320], no_aug=True,
        brightness=[1, 1], contrast=[1, 1], saturation=[1, 1], hue=[0, 0],
        random_resized_crop_scale=(1.0, 1.0), random_resized_crop_ratio=(1.25, 1.25),
        random_selection=False, segment_length=a.n_frames + 1, context_length=None,
        stepsize=1, segment_horizon=None, random_ctx_frame=True, load_action=True,
    )

    sigma_l2, sigma_lp = None, None
    if a.sigma_file and Path(a.sigma_file).exists():
        sj = json.loads(Path(a.sigma_file).read_text())
        sigma_l2 = float(sj.get("sigma_l2", sj.get("sigma", 0.12)))
        sigma_lp = float(sj.get("sigma_lp", 0.18))

    tpf = TOKENS_PER_FRAME + ACTION_DIM
    log_path = out_dir / "log.jsonl"
    history_logs = []

    for u, (pixels, actions) in zip(range(a.updates), loader):
        lr_mult = warmup_cosine_lr_scale(u, a.updates, warmup_updates=10)
        for pg in opt.param_groups:
            pg["lr"] = a.lr * lr_mult

        pixels = pixels.to(device)
        actions = actions.to(device)
        with torch.no_grad():
            enc, _, ctx_tok = proc(pixels, actions, return_interpolated=True, return_ctx_tokens=True)
            ids = enc["input_ids"]
            ctx_len = ids.shape[1] - a.n_frames * tpf
            act = ids[:, ctx_len:].view(a.P, a.n_frames, tpf)[:, :, TOKENS_PER_FRAME:]
            gt_vid = pixels[:, -a.n_frames:].float()  # [P, F, 3, H, W] in [0, 1]

            actor.eval()
            gen_seq = rollout_siblings_kv(actor, ids[:, :ctx_len], act, a.G, TOKENS_PER_FRAME, a.n_frames)
            old_lp, _ = visual_token_logprobs_and_logits(actor, gen_seq, ctx_len, a.n_frames)
            ref_lp, ref_logits = visual_token_logprobs_and_logits(ref, gen_seq, ctx_len, a.n_frames)
            tok_w = entropy_token_weights(ref_logits) if "sibpo" in a.method else None

            # Decode generated sibling visual tokens -> RGB frames [P*G, F, 3, H, W]
            fut_vis = gen_seq[:, ctx_len : ctx_len + a.n_frames * tpf].view(a.P * a.G, a.n_frames, tpf)[:, :, :TOKENS_PER_FRAME]
            ctx_rep = (ctx_tok - VISUAL_TOKEN_NUM).repeat_interleave(a.G, dim=0)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                dec_frames = []
                for s0 in range(0, a.P * a.G, 8):
                    s1 = min(a.P * a.G, s0 + 8)
                    dec_frames.append(vq.detokenize(ctx_rep[s0:s1], fut_vis[s0:s1]).clamp(0, 1)[:, 1:].float())
            pred_vid = torch.cat(dec_frames, dim=0).view(a.P, a.G, a.n_frames, 3, 256, 320)

            flat_p = pred_vid.flatten(2) / np.sqrt(a.n_frames * 3 * 256 * 320)
            flat_y = gt_vid.unsqueeze(1).flatten(2) / np.sqrt(a.n_frames * 3 * 256 * 320)
            d_sib_l2 = torch.cdist(flat_p, flat_p)  # [P, G, G] root-mean-square pixel distance
            d_rec_l2 = torch.cdist(flat_p, flat_y).squeeze(-1)  # [P, G]

            if sigma_l2 is None:
                iu = torch.triu_indices(a.G, a.G, offset=1)
                vals = d_sib_l2[:, iu[0], iu[1]].flatten()
                sigma_l2 = float(vals.median().clamp_min(0.02).item())

            d_sib_lp, d_rec_lp = None, None
            if lpips_fn is not None:
                # Compute L1 + LPIPS on key frames (middle + final frame for fast exact perceptual signal)
                kf = [a.n_frames // 2, a.n_frames - 1]
                pv_k = pred_vid[:, :, kf].reshape(-1, 3, 256, 320) * 2.0 - 1.0
                gv_k = gt_vid[:, kf].unsqueeze(1).expand(-1, a.G, -1, -1, -1, -1).reshape(-1, 3, 256, 320) * 2.0 - 1.0
                lp_y = lpips_fn(pv_k, gv_k).view(a.P, a.G, len(kf)).mean(-1)
                l1_y = (pred_vid - gt_vid.unsqueeze(1)).abs().mean(dim=(2, 3, 4, 5))
                d_rec_lp = l1_y + lp_y
                if a.method in ("sibpo", "sibpo_l1lpips"):
                    # Pairwise perceptual + L1 distance within each sibling group
                    d_sib_lp = torch.zeros(a.P, a.G, a.G, device=device)
                    for p_i in range(a.P):
                        pk = pred_vid[p_i, :, kf].mean(1) * 2.0 - 1.0  # [G, 3, H, W]
                        ii, jj = torch.meshgrid(torch.arange(a.G, device=device), torch.arange(a.G, device=device), indexing="ij")
                        lp_ij = lpips_fn(pk[ii.flatten()], pk[jj.flatten()]).view(a.G, a.G)
                        l1_ij = (pred_vid[p_i, :, None] - pred_vid[p_i, None, :]).abs().mean(dim=(2, 3, 4, 5))
                        d_sib_lp[p_i] = l1_ij + lp_ij
                    if sigma_lp is None:
                        iu = torch.triu_indices(a.G, a.G, offset=1)
                        sigma_lp = float(d_sib_lp[:, iu[0], iu[1]].flatten().median().clamp_min(0.04).item())

            if a.method == "sibpo":
                K, k_y = multiscale_characteristic_kernel(d_sib_l2, d_rec_l2, sigma_l2, d_sib_lp, d_rec_lp, sigma_lp, perc_weight=0.35)
                ow = polynomial_order_weights(a.G - 2, u, warmup_updates=25, device=device)
                adv_out = compute_advantages(preset("sibpo"), K=K, k_y=k_y, running_scale=rs, order_weights=ow)
            elif a.method == "sibpo_m0":
                K = gaussian_kernel(d_sib_l2.double(), sigma_l2)
                k_y = gaussian_kernel(d_rec_l2.double(), sigma_l2)
                adv_out = compute_advantages(preset("sibpo_m0"), K=K, k_y=k_y, running_scale=rs)
            elif a.method == "sibpo_l1lpips":
                K = gaussian_kernel(d_sib_lp.double(), sigma_lp)
                k_y = gaussian_kernel(d_rec_lp.double(), sigma_lp)
                ow = polynomial_order_weights(a.G - 2, u, warmup_updates=25, device=device)
                adv_out = compute_advantages(preset("sibpo"), K=K, k_y=k_y, running_scale=rs, order_weights=ow)
            elif a.method == "diverse_grpo":
                from ...rewards.baselines import spectral_cluster_bonus
                bonus = torch.stack([spectral_cluster_bonus(F.normalize(flat_p[p_i], dim=-1)) for p_i in range(a.P)]).to(device)
                adv_out = compute_advantages(preset("diverse_grpo"), d_y=d_rec_lp if d_rec_lp is not None else d_rec_l2, bonus=bonus)
            else:
                adv_out = compute_advantages(preset("flow_grpo"), d_y=d_rec_lp if d_rec_lp is not None else d_rec_l2)

        actor.train()
        opt.zero_grad(set_to_none=True)
        A_flat = adv_out.advantages.reshape(-1).to(device)
        total_B = a.P * a.G
        mb = 8
        pg_val, kl_val = 0.0, 0.0
        n_mb = (total_B + mb - 1) // mb
        for s0 in range(0, total_B, mb):
            s1 = min(total_B, s0 + mb)
            new_lp_mb, _ = visual_token_logprobs_and_logits(actor, gen_seq[s0:s1], ctx_len, a.n_frames)
            ratio_tok = torch.exp((new_lp_mb - old_lp[s0:s1]).clamp(-8.0, 8.0))
            w_mb = tok_w[s0:s1] if tok_w is not None else None
            pg_mb = dual_clip_ppo_loss(
                A_flat[s0:s1], ratio_tok, clip_range=0.2,
                dual_clip_c=3.0 if "sibpo" in a.method else None, weights=w_mb,
            )
            kl_mb = schulman_k3_kl(new_lp_mb, ref_lp[s0:s1]).mean()
            loss_mb = (pg_mb + (0.0 if a.method == "dph_rl" else a.kl_coef * kl_mb)) / n_mb
            loss_mb.backward()
            pg_val += float(pg_mb.item()) / n_mb
            kl_val += float(kl_mb.item()) / n_mb

        if a.method == "dph_rl":
            # Forward KL to base distribution on recorded/presampled trajectories
            fkl_lp, _ = visual_token_logprobs_and_logits(actor, ids, ctx_len, a.n_frames)
            fkl_loss = -a.kl_coef * fkl_lp.mean()
            fkl_loss.backward()

        gn = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0))
        opt.step()
        if ema is not None:
            ema.update()

        rec_entry = {
            "step": u + 1,
            "pg_loss": round(pg_val, 6),
            "kl_k3": round(kl_val, 6),
            "reward_mean": round(float(adv_out.rewards.mean().item()), 6),
            "rmse_to_gt": round(float(d_rec_l2.mean().item()), 6),
            "sibling_disp_l2": round(float(d_sib_l2.mean().item()), 6),
            "grad_norm": round(gn, 6),
        }
        history_logs.append(rec_entry)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec_entry) + "\n")

    if ema is not None:
        ema.copy_to_model()
    merged = out_dir / "merged_ckpt"
    merged.mkdir(parents=True, exist_ok=True)
    actor.save_pretrained(merged, safe_serialization=True)
    try:
        tok_hf = AutoTokenizer.from_pretrained(a.base)
        tok_hf.save_pretrained(merged)
    except Exception:
        pass
    cfg_p = merged / "config.json"
    cfg_j = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_j["_name_or_path"] = "thuml/rt1-world-model-multi-step-base"
    cfg_p.write_text(json.dumps(cfg_j, indent=2), encoding="utf-8")
    (merged / "trainer_state.json").write_text(
        json.dumps({"run_id": a.run_id, "method": a.method, "max_steps": a.updates,
                    "running_scale": rs.state_dict(), "log_history": history_logs}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "DONE").write_text("ok\n", encoding="utf-8")
    print(f"[standalone_trainer] Saved standard HF safetensors checkpoint to {merged}")


if __name__ == "__main__":
    main()
