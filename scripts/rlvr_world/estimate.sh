#!/usr/bin/env bash
# Base-model pass BEFORE post-training (lr = 0): records the median L2 (or L1+LPIPS) distance
# between siblings of the same history on >= 200 training histories -> fixed kernel bandwidth,
# and stores base-model token sequences for DPH-RL's forward KL.
#   bash scripts/rlvr_world/estimate.sh l2        (and: l1_lpips)
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$(dirname "$0")/common.sh"
DIST=${1:-l2}
mkdir -p "$SIBPO_OUT/rlvr_world"
export SIBPO_MODE=estimate SIBPO_DISTANCE=$DIST SIBPO_SIGMA_FILE="$SIBPO_OUT/rlvr_world/sigma_$DIST.json" \
       SIBPO_DPH_PRESAMPLE="$SIBPO_OUT/rlvr_world/base_samples.pt"
cd "$RLVR"
conda run -n vgpt bash examples/grpo_trainer/run_ctx_msp_vgpt.sh $COMMON algorithm.adv_estimator=sibpo \
    trainer.reward_fn=mae actor_rollout_ref.actor.optim.lr=0.0 trainer.total_training_steps=2 \
    trainer.experiment_name=estimate_$DIST trainer.default_local_dir="$SIBPO_OUT/rlvr_world/estimate_$DIST"
cat "$SIBPO_OUT/rlvr_world/sigma_$DIST.json"
