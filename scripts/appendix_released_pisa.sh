#!/usr/bin/env bash
# Appendix E - released PISA Open-Sora checkpoints (registry model OSP), evaluated without retraining.
#   PSFT (= checkpoints/base) and ORO (Seg / Flow / Depth), 128 generations per PisaBench-
#   distribution frame + one per real drop, with PISA's own sampler (32 frames, 16 fps, 256^2).
#   bash scripts/appendix_released_pisa.sh <eval_id>      (one OSP pass of the registry)
set -euo pipefail
source "$(dirname "$0")/env.sh"
EID=$1
read -r METHOD BENCH < <(python -c "import sys; from sibpo.eval.run import registry_row as r; x=r(sys.argv[1]); print(x['method'], 'dist' if x['benchmark'].startswith('PisaBench') else 'real')" "$EID")
CK=$([ "$METHOD" = psft ] && echo base || echo "$METHOD")
P="$SIBPO_ROOT/third_party/pisa-experiments"
PR="$SIBPO_OUT/videos/pisa_released_prompts"
[ -f "$PR/dist_prompts.txt" ] || python -m sibpo.eval.released_pisa --make_prompts "$PR"
OUTD="$SIBPO_OUT/videos/pisa_released__$CK"; mkdir -p "$OUTD"; ln -sfn "$PR" "$OUTD/prompts"
if [ ! -f "$OUTD/$BENCH/.done" ]; then
  (cd "$P" && conda run -n pisa python scripts/inference.py configs/inference/sample.py \
      --ckpt-path "$SIBPO_CKPT/pisa_released/checkpoints/$CK" --num-frames 32 --fps 16 --save-fps 16 \
      --image-size 256 256 --save-dir "$OUTD/$BENCH" --prompt-path "$PR/${BENCH}_prompts.txt" \
   && conda run -n pisa python process_results.py --root_path "$OUTD/$BENCH")
  touch "$OUTD/$BENCH/.done"
fi
python -m sibpo.eval.released_pisa --score "$OUTD" --eval_id "$EID" --which "$BENCH"
mkdir -p "$SIBPO_OUT/records/_done" && echo ok > "$SIBPO_OUT/records/_done/$EID"
# PISA's environment (Open-Sora + colossalai) is separate:  see third_party/pisa-experiments/README.md
