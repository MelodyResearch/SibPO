"""Stage 08 - presample base-model trajectories for DPH-RL's forward KL.

DPH-RL computes its divergence "using generator functions, requiring only sampling from
the initial policy" - so we draw N trajectories per history ONCE with the base model
(LoRA off) and store latents + per-transition log-probs.  The histories are exactly those
the run will draw (same OnceSampler seed), so the store is per (model, data, seed).

    torchrun --nproc_per_node 4 scripts/08_dph_presample.py --model cosmos25_2b --data mixture_full --seed 0
"""
import argparse

import torch

from sibpo.config import load_config, to_dict
from sibpo.data.histories import OnceSampler, build_mixture, history_tensor
from sibpo.data.presample import PresampleStore
from sibpo.models.base import HistoryBatch, seeded_generator
from sibpo.models.registry import build_world_model
from sibpo.train.common import setup_dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="mixture_full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4, help="trajectories per history")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.model, "dph_rl", a.data, [f"train.seed={a.seed}"] + a.overrides)
    rank, world, device = setup_dist()
    pool = build_mixture(to_dict(cfg.data.manifests), list(cfg.data.get("exclude_families", [])),
                         list(cfg.data.get("exclude_scenarios", [])))
    # all histories of the run (not split by rank), then shard the work over ranks
    s = OnceSampler(pool, int(cfg.train.num_updates), int(cfg.train.P), int(cfg.train.seed), 0, 1,
                    bool(cfg.data.get("balance_families", True)))
    todo = [h for u in range(len(s)) for h in s.batch(u)][rank::world]
    wm = build_world_model(to_dict(cfg.model), device, lora=False)
    store = PresampleStore(cfg.method.presample_dir, device)
    mc = cfg.model
    for h in todo:
        if store.path(h.hid).exists():
            continue
        n_pix = 4 * (h.num_cond_latent_frames - 1) + 1
        hb = HistoryBatch([h.hid], history_tensor(h, mc.height, mc.width, n_pix, mc.fps)[None], [h.prompt],
                          h.num_cond_latent_frames)
        cond = wm.encode(hb).repeat_interleave(a.n)
        gens = [seeded_generator(device, "dph-presample", a.seed, h.hid, k) for k in range(a.n)]
        traj = wm.rollout(cond, generators=gens)
        store.put(h.hid, traj.latents, traj.log_probs)
    print(f"[rank {rank}] presampled {len(todo)} histories -> {cfg.method.presample_dir}")


if __name__ == "__main__":
    main()
