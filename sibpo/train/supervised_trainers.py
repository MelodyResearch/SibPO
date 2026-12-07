"""SFT, DynamicsBoost (asymmetric continuation DPO with pair caching) and PISA-ORO trainers."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.histories import record_tensor
from ..models.base import seeded_generator
from .common import all_reduce_grads, barrier
from .rl_trainer import RLTrainer


class _Base(RLTrainer):
    def _record_latents(self, hs):
        mc = self.cfg.model
        rec = torch.stack([record_tensor(h, mc.height, mc.width, mc.num_frames, h.meta.get("play_fps", mc.fps)) for h in hs])
        return self.wm.encode_video(rec), rec

    @torch.no_grad()
    def _kl_diagnostic(self, hs, n: int = 2) -> float:
        S = self.wm.num_steps
        steps = self.wm.trainable_steps(S)
        tot = 0.0
        for h in hs:
            cond = self.wm.encode(self._history_batch([h])).repeat_interleave(n)
            gens = [seeded_generator(self.device, "kl_diag", h.hid, k) for k in range(n)]
            tr = self.wm.rollout(cond, generators=gens)
            for i in steps:
                _, kl = self.wm.transition_logprob(tr.latents, i, cond, with_ref_kl=True)
                tot += float(kl.mean()) / len(hs)
        return tot

    def _t_sample(self, n):
        if self.wm.kind == "flow":
            return torch.sigmoid(torch.randn(n, device=self.device))
        return torch.rand(n, device=self.device).clamp(0.02, 0.98)

    def train(self):
        t = self.cfg.train
        budget_h = float(t.get("gpu_hours_budget", 0) or 0)
        t0 = time.time()
        u = self.start - 1
        for u in range(self.start, int(t.num_updates)):
            hs = self.sampler.batch(u)
            self.opt.zero_grad(set_to_none=True)
            stats = self.step(u, hs)
            all_reduce_grads(self.params, self.world)
            stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.params, float(t.max_grad_norm)))
            self.opt.step()
            if "kl" not in stats:
                stats["kl"] = self._kl_diagnostic(hs)
            self.log.log(u, **stats)
            self.record_log(u, kl=stats["kl"])
            if (u + 1) % int(t.save_every) == 0:
                self._save(u)
            if budget_h and (time.time() - t0) / 3600 * self.world >= budget_h:
                break
            barrier()
        self._save(max(u, 0), final=True)
        barrier()


class SFTTrainer(_Base):
    def step(self, u, hs):
        G = self.G
        mb = int(self.cfg.train.micro_batch)
        tot, n = 0.0, len(hs) * G
        for h in hs:
            x0, _ = self._record_latents([h])
            cond = self.wm.encode(self._history_batch([h])).repeat_interleave(G)
            x0 = x0.repeat_interleave(G, 0)
            for s in range(0, G, mb):
                idx = slice(s, min(G, s + mb))
                k = x0[idx].shape[0]
                tt = self._t_sample(k)
                loss = self.wm.denoising_loss(x0[idx], cond.index(idx), tt, torch.randn_like(x0[idx]))
                (loss * k / n).backward()
                tot += loss.item() * k / n
        return {"sft_loss": tot}


class DynamicsBoostTrainer(_Base):
    def _cached_pair(self, h, u: int, k: int, cond_short, rec_lat, n2: int):
        cache_dir = self.cfg.method.get("pair_cache_dir")
        if cache_dir:
            cp = Path(cache_dir) / f"{h.hid}__n{n2}__k{k}.pt"
            if cp.exists():
                d = torch.load(cp, map_location=self.device, weights_only=False)
                return d["x_w"], d["x_l"]
        cond_long = self._prefix_cond(cond_short, rec_lat, n2)
        g = [seeded_generator(self.device, "dyn", int(self.cfg.train.seed), u, h.hid, k)]
        with torch.no_grad(), self.wm.reference():
            x_w = self.wm.rollout(cond_long, generators=g, keep_latents=False).final
            x_l = self.wm.rollout(cond_short, generators=g, keep_latents=False).final
        if cache_dir:
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"x_w": x_w.cpu(), "x_l": x_l.cpu()}, cp)
        return x_w, x_l

    def step(self, u, hs):
        m = self.cfg.method
        beta = float(m.get("dpo_beta", 1000.0))
        sft_anchor = float(m.get("sft_anchor_weight", 0.05))
        n2_choices = list(m.get("long_prefix_latent_frames", [2, 3]))
        n_pairs = self.G // 2
        losses, accs = [], []
        for h in hs:
            rec_lat, _ = self._record_latents([h])
            cond_short = self.wm.encode(self._history_batch([h]))
            n1 = h.num_cond_latent_frames
            region = self._region_after(cond_short, n1)
            for k in range(n_pairs):
                n2 = n1 + n2_choices[k % len(n2_choices)] - 1
                x_w, x_l = self._cached_pair(h, u, k, cond_short, rec_lat, n2)
                tt = self._t_sample(1)
                noise = torch.randn_like(x_w)
                mw = self.wm.denoising_loss(x_w, cond_short, tt, noise, reduce=False, region_mask=region)
                ml = self.wm.denoising_loss(x_l, cond_short, tt, noise, reduce=False, region_mask=region)
                with torch.no_grad():
                    rw = self.wm.denoising_loss(x_w, cond_short, tt, noise, reduce=False, region_mask=region, use_reference=True)
                    rl = self.wm.denoising_loss(x_l, cond_short, tt, noise, reduce=False, region_mask=region, use_reference=True)
                inside = -0.5 * beta * ((mw - ml) - (rw - rl))
                loss = -F.logsigmoid(inside).mean() + sft_anchor * mw.mean()
                (loss / (len(hs) * n_pairs)).backward()
                losses.append(loss.item())
                accs.append(float((inside > 0).float().mean()))
        return {"dpo_loss": sum(losses) / len(losses), "dpo_acc": sum(accs) / len(accs)}

    def _prefix_cond(self, cond, rec_lat, n):
        c = cond.cond_latents.clone()
        gm = cond.gen_mask.clone()
        if self.wm.kind == "flow":
            c[:, :, :n] = rec_lat[:, :, :n]
            if gm.shape[2] > 1:
                gm = gm.expand(c.shape[0], *gm.shape[1:]).clone() if gm.shape[0] != c.shape[0] else gm
                gm[:, :, :n] = 0
        else:
            off = getattr(self.wm, "additional", 0)
            c[:, off : off + n] = rec_lat[:, off : off + n]
        return cond.__class__(cond.prompt_embeds, cond.negative_prompt_embeds, c, gm, cond.latent_shape, cond.extra)

    def _region_after(self, cond, n):
        shape = cond.cond_latents.shape
        r = torch.ones(shape, device=self.device)
        if self.wm.kind == "flow":
            r[:, :, :n] = 0
        else:
            off = getattr(self.wm, "additional", 0)
            r[:, : off + n] = 0
        return r


class OROTrainer(_Base):
    def step(self, u, hs):
        from ..rewards.oro import ORO_LOSSES

        m, t, G = self.cfg.method, self.cfg.train, self.G
        loss_fn = ORO_LOSSES[m.oro_reward]
        mc = self.cfg.model
        max_f = int(m.get("decode_frame_stride", 1))
        tot, kl_tot = 0.0, 0.0
        for h in hs:
            cond_h = self.wm.encode(self._history_batch([h]))
            rec = record_tensor(h, mc.height, mc.width, mc.num_frames, h.meta.get("play_fps", mc.fps)).to(self.device)
            gt_masks = None
            if m.oro_reward == "seg":
                import numpy as np
                from ..data.histories import resolve
                z = np.load(resolve(h.meta["record_masks"]))
                gt_masks = torch.from_numpy(z["masks"]).float().to(self.device)
                gt_masks = F.interpolate(gt_masks, size=rec.shape[-2:], mode="nearest")
            for g in range(G):
                gen = [seeded_generator(self.device, "oro", int(t.seed), u, h.hid, g)]
                x0, kl = self.wm.rollout_with_grad(cond_h, gen, grad_steps=m.get("grad_steps", "last_4"), beta_kl=float(t.kl_beta))
                vid = (self.wm.decode_float(x0)[0].permute(1, 0, 2, 3) + 1) / 2
                if max_f > 1:
                    vid_s = vid[::max_f]
                    if m.oro_reward == "seg":
                        lr = loss_fn(vid_s, gt_masks[: vid.shape[0] : max_f], self.device)
                    else:
                        lr = loss_fn(vid_s, (rec[: vid.shape[0] : max_f] + 1) / 2, self.device)
                else:
                    if m.oro_reward == "seg":
                        lr = loss_fn(vid, gt_masks[: vid.shape[0]], self.device)
                    else:
                        lr = loss_fn(vid, (rec[: vid.shape[0]] + 1) / 2, self.device)
                loss = lr + float(t.kl_beta) * kl.mean()
                (loss / (len(hs) * G)).backward()
                tot += lr.item() / (len(hs) * G)
                kl_tot += kl.mean().item() / (len(hs) * G)
        return {"oro_loss": tot, "kl": kl_tot}
