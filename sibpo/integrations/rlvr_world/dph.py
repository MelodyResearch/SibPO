"""DPH-RL forward-KL term for verl's dp_actor (iVideoGPT).

KL(pi_ref || pi_theta) = E_{x ~ pi_ref}[log pi_ref(x) - log pi_theta(x)]; the first term
does not depend on theta, so the gradient is that of the mean NLL of base-model sequences
presampled once (estimate mode of hooks.py).  Weighted by DPH_FKL_COEF.
"""
from __future__ import annotations

import os

import torch

_CACHE = {}


def forward_kl_term(actor, temperature):
    path = os.environ.get("SIBPO_DPH_PRESAMPLE")
    coef = float(os.environ.get("DPH_FKL_COEF", "0"))
    if not path or coef <= 0 or not os.path.exists(path):
        return None
    if "data" not in _CACHE:
        _CACHE["data"] = torch.load(path, map_location="cpu")
        _CACHE["n"] = _CACHE["data"]["responses"].shape[0]
    d, n = _CACHE["data"], _CACHE["n"]
    k = int(os.environ.get("DPH_FKL_BATCH", "8"))
    idx = torch.randint(n, (k,))
    dev = next(actor.actor_module.parameters()).device
    mb = {key: d[key][idx].to(dev) for key in ("input_ids", "attention_mask", "position_ids", "responses")}
    _, log_prob = actor._forward_micro_batch(micro_batch=mb, temperature=temperature)
    resp_mask = mb["attention_mask"][:, -mb["responses"].shape[1]:].float()
    nll = -(log_prob * resp_mask).sum() / resp_mask.sum().clamp_min(1)
    return coef * nll
