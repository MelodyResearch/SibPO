"""GRPO-style post-training for every readout-based method (Algorithm S1) with SibPO convergence stabilization."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from ..config import run_dir, to_dict
from ..core.advantages import AdvantageConfig, RunningScale, compute_advantages, preset
from ..core.kernels import indicator_kernel
from ..core.optimization import (
    AdaptiveKLController,
    OptimizationConfig,
    ParamEMA,
    advantage_flow_weights,
    schulman_k3_kl,
    dual_clip_ppo_loss,
    polynomial_order_weights,
    shaped_matching_kernels,
    snr_transition_weights,
    warmup_cosine_lr_scale,
)
from ..core.sibling_reward import default_order
from ..data.histories import OnceSampler, build_mixture, history_tensor, record_tensor, to_uint8_video
from ..models.base import HistoryBatch, seeded_generator
from ..models.lora import load_lora_state_dict, lora_state_dict, save_peft_lora_dir, trainable_parameters
from ..models.registry import build_world_model
from ..readouts.base import FlippedReadout
from ..readouts.video_readouts import build_readout
from .common import (
    JsonlLogger,
    all_reduce_grads,
    barrier,
    gather_cat,
    is_main,
    latest_checkpoint,
    save_checkpoint,
    seed_everything,
    setup_dist,
)


class RLTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank, self.world, self.device = setup_dist()
        seed_everything(int(cfg.train.seed))
        self.out = run_dir(cfg)
        if is_main():
            self.out.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, self.out / "config.yaml")
        m, t = cfg.method, cfg.train
        self.G, self.P = int(t.G), int(t.P)
        self.base_lr = float(t.lr)
        opt_raw = to_dict(m.get("optimization")) if m.get("optimization") else None
        self.opt_cfg = OptimizationConfig.from_dict(opt_raw)
        m_dict = to_dict(cfg.model)
        if self.opt_cfg.enabled and self.opt_cfg.use_rslora and "use_rslora" not in m_dict:
            m_dict["use_rslora"] = True
        self.wm = build_world_model(m_dict, self.device, lora=True, lora_path=cfg.model.get("init_lora"))
        self.params = trainable_parameters(self.wm.transformer)
        if self.world > 1:
            # Manual gradient averaging assumes identical model replicas.
            import torch.distributed as dist
            with torch.no_grad():
                for param in self.params:
                    dist.broadcast(param, src=0)
            if self.rank:
                seed_everything(int(cfg.train.seed) + self.rank)
        self.ema = ParamEMA(self.params, decay=self.opt_cfg.ema_decay) if (self.opt_cfg.enabled and self.opt_cfg.ema_decay > 0) else None
        self.opt = torch.optim.AdamW(self.params, lr=self.base_lr, betas=(0.9, 0.999), weight_decay=float(t.weight_decay), eps=1e-8)
        self._history_metrics: list[dict] = []

        adv = dict(m.advantage)
        name = adv.pop("preset")
        self.adv_cfg: AdvantageConfig = preset(name, **adv)
        self.adv_cfg.clip = float(t.adv_clip) if t.get("adv_clip") is not None else None
        self.running = RunningScale(
            momentum=float(t.running_momentum),
            debiased=bool(self.opt_cfg.enabled),
            winsor_quantile=0.98 if self.opt_cfg.enabled else None,
        )
        self.kl_ctrl = AdaptiveKLController(float(t.kl_beta), self.opt_cfg.target_kl) if self.opt_cfg.adaptive_kl else None

        pool = build_mixture(
            to_dict(cfg.data.manifests),
            exclude_families=list(cfg.data.get("exclude_families", [])),
            exclude_scenarios=list(cfg.data.get("exclude_scenarios", [])),
        )
        self.sampler = OnceSampler(
            pool, int(t.num_updates), self.P, int(t.seed), self.rank, self.world,
            balance_families=bool(cfg.data.get("balance_families", True)),
        )
        self._readouts = {}
        self.log = JsonlLogger(self.out / "log.jsonl", is_main())
        self.start = 0
        self._maybe_resume()

    def record_log(self, u: int, kl=None, reward=None, scale=None, clipfrac=None, multi=None):
        vals = [float("nan") if v is None else float(v) for v in (kl, reward, scale, clipfrac, multi)]
        if self.world > 1:
            import torch.distributed as dist
            x = torch.tensor(vals, device=self.device, dtype=torch.float64)
            dist.all_reduce(x)
            vals = (x / self.world).tolist()
        if is_main():
            from ..records.io import RecordWriter
            RecordWriter().write(
                "training_logs",
                [dict(
                    run_id=str(self.cfg.run.name), update=u + 1, kl_to_reference=vals[0],
                    mean_reward=vals[1], advantage_scale_c=vals[2], ppo_clip_fraction=vals[3],
                    frac_groups_with_two_or_more_outcome_cells=vals[4],
                )],
                shard=str(self.cfg.run.name),
                append=True,
            )

    def readout(self, family):
        if family not in self._readouts:
            r = build_readout(family, self.device, to_dict(self.cfg.readout))
            eta = float(self.cfg.method.get("judge_flip", 0.0))
            self._readouts[family] = FlippedReadout(r, eta, seed=int(self.cfg.train.seed)) if eta > 0 else r
        return self._readouts[family]

    def _history_batch(self, hs):
        mc = self.cfg.model
        k = max(h.num_cond_latent_frames for h in hs)
        n_pix = 4 * (k - 1) + 1
        frames = torch.stack([history_tensor(h, mc.height, mc.width, n_pix, h.meta.get("play_fps", mc.fps)) for h in hs])
        return HistoryBatch([h.hid for h in hs], frames, [h.prompt for h in hs], k)

    def _maybe_resume(self):
        ck = latest_checkpoint(self.out)
        if ck is None:
            return
        st = torch.load(ck, map_location="cpu", weights_only=False)
        load_lora_state_dict(self.wm.transformer, st["lora"])
        self.opt.load_state_dict(st["optim"])
        self.running.load_state_dict(st["running"])
        self.start = int(st["update"]) + 1
        if is_main():
            print(f"[resume] {ck} -> update {self.start}")

    def _save(self, u, final=False):
        if not is_main():
            return
        if self.ema is not None:
            self.ema.copy_to_model()
        try:
            base_id = str(self.cfg.model.get("canonical_hf_id") or self.cfg.model.get("pretrained", ""))
            tstate = {"step": u + 1, "max_steps": int(self.cfg.train.num_updates),
                      "running_scale": self.running.state_dict(), "log_history": self._history_metrics[-20:]}
            st = dict(lora=lora_state_dict(self.wm.transformer), optim=self.opt.state_dict(),
                      running=self.running.state_dict(), update=u, config=to_dict(self.cfg))
            save_checkpoint(self.out / "ckpt" / f"update_{u + 1:04d}.pt", **st)
            save_peft_lora_dir(self.wm.transformer, self.out / f"checkpoint-{u + 1:04d}", base_id, extra_trainer_state=tstate)
            if final:
                save_checkpoint(self.out / "final.pt", lora=st["lora"], running=self.running.state_dict(), update=u, config=st["config"])
                save_peft_lora_dir(self.wm.transformer, self.out, base_id, extra_trainer_state=tstate)
                (self.out / "DONE").write_text("ok\n")
        finally:
            if self.ema is not None:
                self.ema.restore_model()

    @torch.no_grad()
    def collect(self, u, hs):
        m, G = self.cfg.method, self.G
        conds = [self.wm.encode(self._history_batch([h])) for h in hs]
        trajs = []
        seed = int(self.cfg.train.seed)
        for p, h in enumerate(hs):
            cg = conds[p].repeat_interleave(G)
            gens = [seeded_generator(self.device, "train", seed, u, h.hid, g) for g in range(G)]
            shared = seeded_generator(self.device, "train-shared", seed, u, h.hid) if m.get("shared_init") else None
            trajs.append(self.wm.rollout(cg, generators=gens, shared_init=shared))
        videos = [self.wm.decode(tr.final) for tr in trajs]

        cells, rec, unr_cells, d_sib_list = [], [], [], []
        for p, h in enumerate(hs):
            ro = self.readout(h.family)
            metas = [dict(h.meta, flip_key=f"{h.hid}|{u}|{g}") for g in range(G)]
            c_p = ro(videos[p], metas).cells
            cells.append(c_p)
            unr_cells.append(ro.unreadable_cell)
            rc = torch.tensor([int(h.meta["record_cell"])])
            if isinstance(ro, FlippedReadout):
                rc = ro.flip(rc, [f"{h.hid}|{u}|record"])
            rec.append(rc)
            d_mat = torch.stack([ro.distance(c_p, c_p[j].expand(G)) for j in range(G)], dim=-1)
            d_sib_list.append(d_mat)
        cells = torch.stack(cells)
        rec = torch.cat(rec)
        d_rec_list = [self.readout(h.family).distance(cells[p], rec[p].expand(G)) for p, h in enumerate(hs)]
        d_y = torch.stack(d_rec_list)

        pen = None
        ow = None
        if m.get("partner", "siblings") == "other_history":
            all_cells = gather_cat(cells.to(self.device)).cpu()
            Ptot = all_cells.shape[0]
            mine = torch.arange(self.rank * len(hs), (self.rank + 1) * len(hs))
            partner = all_cells[(mine + 1) % Ptot]
            K = (cells.unsqueeze(-1) == partner.unsqueeze(-2)).double()
            k_y = (cells == rec.unsqueeze(-1)).double()
        elif self.opt_cfg.enabled and self.adv_cfg.reward == "sibling":
            cont_dr, cont_ds = None, None
            if float(self.opt_cfg.cont_kernel_weight) > 0.0:
                mc = self.cfg.model
                cont_dr, cont_ds = [], []
                for p_i, h in enumerate(hs):
                    f_gen = trajs[p_i].final.float().flatten(1)
                    dim_s = max(float(f_gen.shape[1]) ** 0.5, 1.0)
                    f_gen = f_gen / dim_s
                    r_vid = record_tensor(h, mc.height, mc.width, mc.num_frames, h.meta.get("play_fps", mc.fps))[None]
                    f_rec = self.wm.encode_video(r_vid).float().flatten(1) / dim_s
                    cont_dr.append(torch.cdist(f_gen, f_rec).squeeze(-1).cpu())
                    cont_ds.append(torch.cdist(f_gen, f_gen).cpu())
            K, k_y, pen = shaped_matching_kernels(
                cells, rec, d_rec_list, d_sib_list, unr_cells, u, self.opt_cfg,
                cont_d_rec=cont_dr, cont_d_sib=cont_ds,
            )
            M_eff = self.adv_cfg.M if self.adv_cfg.M is not None else default_order(G, self.adv_cfg.lam)
            ow = polynomial_order_weights(M_eff, u, self.opt_cfg.order_warmup_updates, device=cells.device)
        else:
            K = indicator_kernel(cells)
            k_y = (cells == rec.unsqueeze(-1)).double()

        external, bonus = None, None
        src = m.get("reward_source", "readout")
        if src == "l1_lpips":
            from ..rewards.baselines import l1_lpips_reward
            mc = self.cfg.model
            external = torch.stack([
                l1_lpips_reward(videos[p], to_uint8_video(record_tensor(h, mc.height, mc.width, mc.num_frames, h.meta.get("play_fps", mc.fps))), self.device)
                for p, h in enumerate(hs)
            ])
        elif src == "ebft":
            from ..rewards.baselines import ebft_reward
            mc = self.cfg.model
            ext = []
            for p, h in enumerate(hs):
                cg = conds[p]
                f_gen = self.wm.features(trajs[p].final, cg.repeat_interleave(G))
                rec_lat = self.wm.encode_video(record_tensor(h, mc.height, mc.width, mc.num_frames, h.meta.get("play_fps", mc.fps))[None])
                f_rec = self.wm.features(rec_lat, cg)[0]
                ext.append(ebft_reward(f_gen, f_rec))
            external = torch.stack(ext)
        if float(self.adv_cfg.bonus_weight) > 0:
            from ..rewards.baselines import spectral_cluster_bonus, video_features_dino
            bonus = torch.stack([spectral_cluster_bonus(video_features_dino(videos[p], self.device)) for p in range(len(hs))])

        adv = compute_advantages(
            self.adv_cfg, K=K, k_y=k_y, d_y=d_y, external=external, bonus=bonus,
            running_scale=self.running, order_weights=ow, additive_penalty=pen,
        )
        return trajs, cells, rec, adv

    def update(self, u, trajs, adv):
        t, m, G = self.cfg.train, self.cfg.method, self.G
        if self.opt_cfg.enabled and self.opt_cfg.lr_warmup_updates > 0:
            lr_mult = warmup_cosine_lr_scale(u, int(t.num_updates), self.opt_cfg.lr_warmup_updates)
            for pg in self.opt.param_groups:
                pg["lr"] = self.base_lr * lr_mult

        S = trajs[0].num_steps
        steps = self.wm.trainable_steps(S)
        if float(t.get("timestep_fraction", 1.0)) < 1.0:
            steps = sorted(random.sample(steps, max(1, int(round(len(steps) * float(t.timestep_fraction))))))
        step_w_map = dict(zip(steps, snr_transition_weights(steps, S).tolist())) if (self.opt_cfg.enabled and self.opt_cfg.snr_step_weighting) else {s: 1.0 for s in steps}

        mb = int(t.micro_batch)
        n_mb = math.ceil(G / mb)
        denom = len(trajs) * len(steps) * n_mb
        beta = self.kl_ctrl.value if self.kl_ctrl is not None else float(t.kl_beta)
        kl_mode = m.get("kl", "reverse")
        dual_c = self.opt_cfg.dual_clip_c if self.opt_cfg.enabled else None
        stats = {"pg": 0.0, "kl": 0.0, "clipfrac": 0.0, "ratio_dev": 0.0, "fkl": 0.0}
        self.opt.zero_grad(set_to_none=True)

        for p, tr in enumerate(trajs):
            A = adv.advantages[p].to(self.device)
            for i in random.sample(steps, len(steps)):
                sw = float(step_w_map[i])
                for s0 in range(0, G, mb):
                    idx = slice(s0, min(G, s0 + mb))
                    cond = tr.cond.index(idx)
                    logp, kl = self.wm.transition_logprob(tr.latents[idx], i, cond, with_ref_kl=True)
                    old = tr.log_probs[idx, i].to(self.device)
                    dof_s = float(self.opt_cfg.dof_logprob_scale) if self.opt_cfg.enabled else 1.0
                    ratio = torch.exp(((logp - old) * dof_s).clamp(-6.0, 6.0))
                    pg = sw * dual_clip_ppo_loss(A[idx], ratio, clip_range=float(t.clip_range), dual_clip_c=dual_c)
                    loss = pg + (beta * kl.mean() if (kl is not None and kl_mode == "reverse") else 0.0)
                    (loss / denom).backward()
                    with torch.no_grad():
                        stats["pg"] += pg.item() / denom
                        stats["kl"] += (kl.mean().item() if kl is not None else 0.0) / denom
                        stats["clipfrac"] += ((ratio - 1).abs() > float(t.clip_range)).float().mean().item() / denom
                        stats["ratio_dev"] += (ratio - 1).abs().mean().item() / denom

        if self.opt_cfg.enabled and float(self.opt_cfg.awfm_weight) > 0:
            aw_w = float(self.opt_cfg.awfm_weight) / max(len(trajs), 1)
            for p, tr in enumerate(trajs):
                w_g = advantage_flow_weights(adv.advantages[p].to(self.device), temp=float(self.opt_cfg.awfm_temp), positive_only=True)
                top_idx = torch.topk(w_g, k=min(2, len(w_g))).indices
                w_top = w_g[top_idx] / w_g[top_idx].sum().clamp_min(1e-6)
                x0_sub = tr.final[top_idx].to(self.device)
                c_sub = tr.cond.index(top_idx)
                t_u = torch.empty((len(top_idx),), device=self.device).uniform_(float(self.opt_cfg.awfm_t_min), float(self.opt_cfg.awfm_t_max))
                per_fm = self.wm.denoising_loss(x0_sub, c_sub, t_u, torch.randn_like(x0_sub), reduce=False)
                (aw_w * (per_fm * w_top).sum()).backward()
        stats["kl_traj"] = stats["kl"] * len(steps)
        if self.kl_ctrl is not None:
            self.kl_ctrl.update(stats["kl_traj"])
        if kl_mode == "forward_base":
            stats["fkl"] = self._forward_kl_to_base(beta)
        all_reduce_grads(self.params, self.world)
        gn = torch.nn.utils.clip_grad_norm_(self.params, float(t.max_grad_norm))
        self.opt.step()
        if self.ema is not None:
            self.ema.update()
        stats["grad_norm"] = float(gn)
        self._history_metrics.append({"step": u + 1, **{k: round(float(v), 6) for k, v in stats.items()}})
        return stats

    def _forward_kl_to_base(self, beta: float) -> float:
        """DPH-RL multi-step stratified forward KL on presampled base trajectories."""
        from ..data.presample import PresampleStore

        if not hasattr(self, "_presample"):
            self._presample = PresampleStore(self.cfg.method.presample_dir, self.device)
        hs = self._current
        tot = 0.0
        n_take = int(self.cfg.method.get("presample_per_history", 2))
        n_steps_eval = int(self.cfg.method.get("fkl_steps_per_update", 2))
        for h in hs:
            lat, ref_lp = self._presample.get(h.hid, n_take)
            hb = self._history_batch([h])
            cond = self.wm.encode(hb).repeat_interleave(lat.shape[0])
            cand_steps = self.wm.trainable_steps(lat.shape[1] - 1)
            chosen = random.sample(cand_steps, min(len(cand_steps), n_steps_eval))
            for i in chosen:
                logp, _ = self.wm.transition_logprob(lat, i, cond, with_ref_kl=False)
                fkl = (ref_lp[:, i].to(self.device) - logp).mean()
                (beta * fkl / (len(hs) * len(chosen))).backward()
                tot += fkl.item() / (len(hs) * len(chosen))
        return tot

    def train(self):
        t = self.cfg.train
        for u in range(self.start, int(t.num_updates)):
            hs = self.sampler.batch(u)
            self._current = hs
            trajs, cells, rec, adv = self.collect(u, hs)
            stats = self.update(u, trajs, adv)
            distinct = torch.tensor([len(set(c.tolist())) for c in cells], dtype=torch.float32)
            unread = torch.tensor([float((c == self.readout(h.family).unreadable_cell).float().mean()) for c, h in zip(cells, hs)])
            self.log.log(
                u, reward_mean=float(adv.rewards.mean()), adv_abs=float(adv.advantages.abs().mean()),
                scale=float(adv.scale) if not torch.is_tensor(adv.scale) else float(adv.scale.mean()),
                distinct_cells=float(gather_cat(distinct.to(self.device)).mean()),
                unreadable=float(gather_cat(unread.to(self.device)).mean()),
                agree_record=float(gather_cat((cells == rec[:, None]).float().mean(1).to(self.device)).mean()),
                omega=float(adv.extras["omega"].mean()) if "omega" in adv.extras else None,
                rho=float(adv.extras["rho"].mean()) if "rho" in adv.extras else None,
                families=[h.family for h in hs], **stats,
            )
            self.record_log(
                u, kl=stats["kl_traj"], reward=float(adv.rewards.mean()),
                scale=float(adv.scale) if not torch.is_tensor(adv.scale) else float(adv.scale.mean()),
                clipfrac=stats["clipfrac"], multi=float((distinct >= 2).float().mean()),
            )
            if (u + 1) % int(t.save_every) == 0 and u + 1 < int(t.num_updates):
                self._save(u)
            barrier()
        self._save(int(t.num_updates) - 1, final=True)
        barrier()
