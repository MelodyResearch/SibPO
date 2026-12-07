"""Idempotently patch RLVR-World's verl fork (pinned commit e1b8b6f) for the SibPO family.

    python -m sibpo.integrations.rlvr_world.patch third_party/RLVR-World

Edits (each guarded by a ``# >>> SibPO`` marker, so re-running is a no-op):
1. ray_trainer.py  msp_reward_fn       -> stash decoded futures / group distances
2. ray_trainer.py  compute_advantage   -> 'sibpo' | 'sibpo_m0' | 'diverse_grpo' estimators
3. ray_trainer.py  use_critic checks   -> accept the new estimator names (2 places)
4. dp_actor.py     update_policy       -> DPH-RL forward KL on presampled base sequences
"""
from __future__ import annotations

import sys
from pathlib import Path

MARK = "# >>> SibPO"

PATCHES = {
    "vid_wm/verl/verl/trainer/ppo/ray_trainer.py": [
        (
            "        if 'recon_loss' in detokenize_output.batch.keys():\n"
            "            recon_loss = detokenize_output.batch['recon_loss']\n"
            "        else:\n"
            "            pred = detokenize_output.batch['pixels'].clamp(0.0, 1.0)[:, 1:]\n"
            "            real = pixels[:, 2:]\n",
            "        " + MARK + " stash decoded futures for sibling-paired kernels\n"
            "        from sibpo.integrations.rlvr_world.hooks import stash_predictions\n"
            "        stash_predictions(self, batch, detokenize_output, pixels)\n"
            "        # <<< SibPO\n",
            "before",
        ),
        (
            "        data.batch['advantages'] = advantages\n"
            "        data.batch['returns'] = returns\n"
            "    else:\n"
            "        raise NotImplementedError\n"
            "    return data\n",
            "    elif str(adv_estimator) in ('sibpo', 'sibpo_m0', 'diverse_grpo'):  " + MARK + "\n"
            "        from sibpo.integrations.rlvr_world.hooks import sibpo_family_advantage\n"
            "        advantages, returns = sibpo_family_advantage(data, str(adv_estimator))\n"
            "        data.batch['advantages'] = advantages\n"
            "        data.batch['returns'] = returns\n",
            "before_else",
        ),
        (
            "                AdvantageEstimator.RLOO, AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE\n"
            "        ]:",
            "                AdvantageEstimator.RLOO, AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,\n"
            "                'sibpo', 'sibpo_m0', 'diverse_grpo',  " + MARK + "\n"
            "        ]:",
            "replace_all",
        ),
    ],
    "vid_wm/verl/verl/workers/actor/dp_actor.py": [
        (
            "                    if self.config.use_dynamic_bsz:\n"
            "                        # relative to the dynamic bsz\n"
            "                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)\n",
            "                    " + MARK + " DPH-RL: forward KL to presampled base-model sequences\n"
            "                    from sibpo.integrations.rlvr_world.dph import forward_kl_term\n"
            "                    _fkl = forward_kl_term(self, temperature)\n"
            "                    if _fkl is not None:\n"
            "                        policy_loss = policy_loss + _fkl\n"
            "                        metrics['actor/dph_forward_kl'] = _fkl.detach().item()\n"
            "                    # <<< SibPO\n",
            "before",
        ),
    ],
}


def apply(root: str):
    root = Path(root)
    for rel, edits in PATCHES.items():
        p = root / rel
        src = p.read_text()
        for anchor, insert, mode in edits:
            if MARK in src and insert.split("\n")[0].strip() in src:
                continue
            if anchor not in src:
                raise RuntimeError(f"anchor not found in {rel}; is RLVR-World at commit e1b8b6f?\n{anchor}")
            if mode == "before":
                src = src.replace(anchor, insert + anchor, 1)
            elif mode == "before_else":
                head, else_part = anchor.split("    else:\n", 1)
                src = src.replace(anchor, head + insert + "    else:\n" + else_part, 1)
            elif mode == "replace_all":
                src = src.replace(anchor, insert)
        p.write_text(src)
        print(f"patched {rel}")


if __name__ == "__main__":
    apply(sys.argv[1] if len(sys.argv) > 1 else "third_party/RLVR-World")
