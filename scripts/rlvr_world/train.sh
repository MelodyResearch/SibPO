#!/usr/bin/env bash
# One iVideoGPT post-training run (Table S3).
#   bash scripts/rlvr_world/train.sh <method code> <seed> [run_id]
#   Set RLVR_BACKEND=standalone to run via pure PyTorch/Accelerate without Ray/vLLM.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$(dirname "$0")/common.sh"
M=$1; SEED=${2:-0}; RUN_ID=${3:-IVG/$1/rt1/G8/u150/s$SEED}
case $M in
  sft)            exec bash "$(dirname "$0")/sft.sh" "$SEED" "$RUN_ID" ;;
  dynboost)       exec bash "$(dirname "$0")/dynamicsboost.sh" "$SEED" "$RUN_ID" ;;
  rlvr_retrained) M=rlvr_world ;;
  divgrpo)        M=diverse_grpo ;;
  dphrl)          M=dph_rl ;;
esac
NAME="${RUN_ID//\//__}"
OUTD="$SIBPO_OUT/runs/$RUN_ID"; mkdir -p "$OUTD"
[ -f "$OUTD/DONE" ] && { echo "done: $NAME"; exit 0; }

if [ "${RLVR_BACKEND:-verl}" = "standalone" ]; then
  SIGMA_ARG="$SIBPO_OUT/rlvr_world/sigma_l2.json"
  [ "$M" = "sibpo_l1lpips" ] && SIGMA_ARG="$SIBPO_OUT/rlvr_world/sigma_l1_lpips.json"
  conda run -n vgpt accelerate launch --num_processes $NGPU -m sibpo.integrations.rlvr_world.standalone_trainer \
      --rlvr_root "$SIBPO_ROOT/third_party/RLVR-World" --base "$BASE" --tokenizer "$TOK" \
      --dataset_path "$RT1" --method "$M" --sigma_file "$SIGMA_ARG" \
      --presample_file "$SIBPO_OUT/rlvr_world/base_samples.pt" \
      --out "$OUTD" --run_id "$RUN_ID" --seed "$SEED" --G "$G" --updates "$STEPS" --lr "$LR" --kl_coef "$KL_COEF"
  exit 0
fi

EXTRA="actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=$KL_COEF actor_rollout_ref.actor.optim.lr=$LR"
case $M in
  rlvr_world)     EST=grpo ;;
  sibpo)          EST=sibpo; export SIBPO_DISTANCE=l2       SIBPO_SIGMA_FILE="$SIBPO_OUT/rlvr_world/sigma_l2.json" ;;
  sibpo_l1lpips)  EST=sibpo; export SIBPO_DISTANCE=l1_lpips SIBPO_SIGMA_FILE="$SIBPO_OUT/rlvr_world/sigma_l1_lpips.json" ;;
  diverse_grpo)   EST=diverse_grpo; export SIBPO_DISTANCE=l2 SIBPO_SIGMA_FILE="$SIBPO_OUT/rlvr_world/sigma_l2.json" ;;
  dph_rl)         EST=grpo; EXTRA="actor_rollout_ref.actor.use_kl_loss=False"
                  export SIBPO_DPH_PRESAMPLE="$SIBPO_OUT/rlvr_world/base_samples.pt" DPH_FKL_COEF=${DPH_FKL_COEF:-$KL_COEF} ;;
  *) echo "unknown method $M"; exit 1 ;;
esac
export SIBPO_MODE=train
cd "$RLVR"
conda run -n vgpt bash examples/grpo_trainer/run_ctx_msp_vgpt.sh $COMMON $EXTRA algorithm.adv_estimator=$EST \
    trainer.reward_fn=mae ++data.seed=$SEED trainer.total_training_steps=$STEPS trainer.experiment_name=$NAME trainer.default_local_dir="$OUTD/verl"
CK=$(ls -d "$OUTD"/verl/global_step_*/actor | sort -V | tail -1)
conda run -n vgpt python merge_sharded_ckpts.py --ckpt_path "$CK" --config_path "$(python -c "from huggingface_hub import snapshot_download as s; print(s('$BASE'))")"
mv "$CK/../merged_ckpt" "$OUTD/merged_ckpt" 2>/dev/null || mv merged_ckpt "$OUTD/merged_ckpt"
touch "$OUTD/DONE"
