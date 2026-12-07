#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$(dirname "$0")/common.sh"
SEED=${1:-0}; RUN_ID=${2:-IVG/dynboost/rt1/G8/u150/s$SEED}
conda run -n vgpt accelerate launch --num_processes $NGPU -m sibpo.integrations.rlvr_world.token_dpo \
   --rlvr_root "$SIBPO_ROOT/third_party/RLVR-World" --base $BASE --tokenizer $TOK --dataset_path "$RT1" \
   --out "$SIBPO_OUT/runs/$RUN_ID" --seed $SEED
