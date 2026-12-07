"""SibPO inside RLVR-World's verl fork (iVideoGPT on RT-1, Section 6.4 / Table S3).

``patch.py`` inserts two calls into ``verl/trainer/ppo/ray_trainer.py``:

* ``stash_predictions(trainer, batch, detokenize_output, pixels)`` in ``msp_reward_fn``
  right after the decoded futures are available.  It stores, per generation, the
  kernel with every member of its group and with the recorded future.  The kernel
  is Gaussian on the Euclidean (L2) distance of decoded futures with a bandwidth
  FIXED before training (median L2 between base-model siblings on >= 200 training
  histories, Appendix B), or on the L1 + LPIPS distance for the variant row.
* ``sibpo_family_advantage(data, estimator)`` in ``compute_advantage``: groups by
  ``uid`` and calls the same :func:`sibpo.core.advantages.compute_advantages` used for
  the video models.  The scalar advantage is broadcast over the response tokens
  (outcome advantage, as GRPO does).

Environment (set by scripts/rlvr_world/*.sh):
  SIBPO_ESTIMATOR    sibpo | sibpo_m0 | diverse_grpo
  SIBPO_DISTANCE     l2 | l1_lpips
  SIBPO_SIGMA_FILE   json with {"sigma": ...}; written in estimate mode
  SIBPO_MODE         train | estimate   (estimate: record distances + base samples, zero advantages)
  SIBPO_DPH_PRESAMPLE  path for base-model token sequences collected in estimate mode
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import torch

from ...core.advantages import RunningScale, compute_advantages, preset
from ...core.kernels import gaussian_kernel

_STATE = {"running": RunningScale(0.9), "dists": [], "presample": []}


def _env(k, d=None):
    return os.environ.get(k, d)


def _groups(uids):
    g = defaultdict(list)
    for i, u in enumerate(uids):
        g[u].append(i)
    return list(g.values())


def _sigma():
    p = _env("SIBPO_SIGMA_FILE")
    if p and os.path.exists(p):
        return float(json.load(open(p))["sigma"])
    raise RuntimeError("SIBPO_SIGMA_FILE missing: run scripts/rlvr_world/estimate_bandwidth.sh first")


@torch.no_grad()
def stash_predictions(trainer, batch, detokenize_output, pixels):
    if "pixels" not in detokenize_output.batch.keys() or "uid" not in batch.non_tensor_batch:
        return  # validation batches carry no group ids
    pred = detokenize_output.batch["pixels"].clamp(0.0, 1.0)[:, 1:].float()     # [B, T, C, H, W]
    real = pixels[:, 2:].float().to(pred.device)
    B = pred.shape[0]
    uids = batch.non_tensor_batch["uid"]
    groups = _groups(uids)
    dist_mode = _env("SIBPO_DISTANCE", "l2")
    Gmax = max(len(g) for g in groups)
    D = torch.full((B, Gmax), float("nan"))
    Dy = torch.zeros(B)
    pos = torch.zeros(B, dtype=torch.long)
    flat = pred.flatten(1)
    for g in groups:
        idx = torch.tensor(g)
        f = flat[idx]
        if dist_mode == "l2":
            dg = torch.cdist(f.double(), f.double())
            dy = (f - real[idx].flatten(1)).double().norm(dim=1)
        else:
            dg, dy = _l1_lpips_group(trainer, pred[idx], real[idx[0]])
        for k, i in enumerate(g):
            D[i, : len(g)] = dg[k].cpu().float()
            Dy[i] = float(dy[k])
            pos[i] = k
        if _env("SIBPO_MODE") == "estimate":
            iu = np.triu_indices(len(g), 1)
            _STATE["dists"].extend(dg.cpu().numpy()[iu].tolist())
    batch.batch["sibpo_dist_row"] = D
    batch.batch["sibpo_dist_y"] = Dy
    batch.batch["sibpo_pos"] = pos
    if _env("SIBPO_MODE") == "estimate":
        _maybe_write_estimates(batch)


def _l1_lpips_group(trainer, pred, real):
    from verl import DataProto

    G, T = pred.shape[:2]
    ii, jj = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    a, b = pred[ii.flatten()], pred[jj.flatten()]
    l1 = (a - b).abs().mean(dim=(1, 2, 3, 4))
    lp = trainer.tokenizer_wg.perceptual_loss(DataProto.from_single_dict({
        "real": a.reshape(-1, *a.shape[2:]), "pred": b.reshape(-1, *b.shape[2:])})).batch["perceptual_loss"]
    lp = lp.reshape(G * G, T).mean(1).to(l1.device)
    dg = (l1 + lp).view(G, G).double()
    ry = real.unsqueeze(0).expand_as(pred)
    lpy = trainer.tokenizer_wg.perceptual_loss(DataProto.from_single_dict({
        "real": ry.reshape(-1, *ry.shape[2:]), "pred": pred.reshape(-1, *pred.shape[2:])})).batch["perceptual_loss"]
    dy = (pred - ry).abs().mean(dim=(1, 2, 3, 4)) + lpy.reshape(G, T).mean(1).to(pred.device)
    return dg, dy.double()


def _maybe_write_estimates(batch):
    n_groups = len(_groups(batch.non_tensor_batch["uid"]))
    _STATE.setdefault("histories", 0)
    _STATE["histories"] += n_groups
    keep = ["input_ids", "attention_mask", "position_ids", "responses"]
    if _env("SIBPO_DPH_PRESAMPLE"):
        _STATE["presample"].append({k: batch.batch[k].cpu() for k in keep if k in batch.batch.keys()})
    if _STATE["histories"] >= 200 and _env("SIBPO_SIGMA_FILE"):
        sigma = float(np.median(_STATE["dists"]))
        json.dump({"sigma": sigma, "n_pairs": len(_STATE["dists"]), "n_histories": _STATE["histories"],
                   "distance": _env("SIBPO_DISTANCE", "l2")}, open(_env("SIBPO_SIGMA_FILE"), "w"))
        if _env("SIBPO_DPH_PRESAMPLE"):
            cat = {k: torch.cat([d[k] for d in _STATE["presample"]]) for k in _STATE["presample"][0]}
            torch.save(cat, _env("SIBPO_DPH_PRESAMPLE"))


def sibpo_family_advantage(data, estimator: str):
    """Returns (advantages, returns) [B, response_len] like verl's other estimators."""
    mask = data.batch["response_mask"]
    B = mask.shape[0]
    if _env("SIBPO_MODE") == "estimate":
        z = torch.zeros_like(mask, dtype=torch.float32)
        return z, z
    sigma = _sigma()
    groups = _groups(data.non_tensor_batch["uid"])
    D = data.batch["sibpo_dist_row"]
    Dy = data.batch["sibpo_dist_y"]
    pos = data.batch["sibpo_pos"]
    G = len(groups[0])
    assert all(len(g) == G for g in groups), "all groups must have G siblings"
    K = torch.zeros(len(groups), G, G, dtype=torch.float64)
    ky = torch.zeros(len(groups), G, dtype=torch.float64)
    order = []
    for p, g in enumerate(groups):
        g = sorted(g, key=lambda i: int(pos[i]))
        order.append(g)
        rows = torch.stack([D[i, :G] for i in g]).double()
        K[p] = gaussian_kernel(rows, sigma)
        ky[p] = gaussian_kernel(torch.stack([Dy[i] for i in g]).double(), sigma)
    name = {"sibpo": "sibpo", "sibpo_m0": "sibpo_m0", "diverse_grpo": "diverse_grpo"}[estimator]
    cfg = preset(name)
    bonus = None
    if name == "diverse_grpo":
        from ...rewards.baselines import spectral_cluster_bonus
        bonus = torch.stack([spectral_cluster_bonus(torch.nn.functional.normalize(1 - K[p].float(), dim=-1))
                             for p in range(len(groups))])
        cfg.reward = "external"
        out = compute_advantages(cfg, external=torch.log(ky.clamp_min(1e-12)), bonus=bonus)
    else:
        out = compute_advantages(cfg, K=K, k_y=ky, running_scale=_STATE["running"])
    adv = torch.zeros(B, dtype=torch.float32)
    for p, g in enumerate(order):
        for k, i in enumerate(g):
            adv[i] = out.advantages[p, k]
    adv = adv.unsqueeze(-1) * mask
    return adv, adv
