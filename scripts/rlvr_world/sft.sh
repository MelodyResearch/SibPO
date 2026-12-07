#!/usr/bin/env bash
# SFT on RT-1: continue likelihood training of the base world model for the same GPU hours.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$(dirname "$0")/common.sh"
SEED=${1:-0}; RUN_ID=${2:-IVG/sft/rt1/G8/u150/s$SEED}; OUTD="$SIBPO_OUT/runs/$RUN_ID"
cd "$SIBPO_ROOT/third_party/RLVR-World/vid_wm/ivideogpt"
conda run -n vgpt accelerate launch --num_processes $NGPU train_vgpt.py --config_name configs/vgpt/ctx_llama_small.json \
   --pretrained_model_name_or_path $TOK --pretrained_transformer_path $BASE --dataset_path "$RT1" \
   --processor_type ctx_msp --segment_length 8 --per_device_train_batch_size 16 --learning_rate 1e-5 \
   --max_train_steps ${SFT_STEPS:-3000} --seed $SEED --output_dir "$OUTD" --skip_first_val
python transform_vgpt_checkpoint.py --resume_from_checkpoint "$OUTD" --save_dir "$OUTD/merged_ckpt" --dataset_path "$RT1" \
   --pretrained_model_name_or_path $TOK --processor_type ctx_msp --config_name configs/vgpt/ctx_llama_small.json
touch "$OUTD/DONE"
