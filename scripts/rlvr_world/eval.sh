#!/usr/bin/env bash
# One iVideoGPT evaluation pass of the registry (Table S3 / App. E): RT-1 per-generation MSE / LPIPS
# (100 futures per history) + dispersion (first 32) + Real2Sim (5 policies x 10 tasks x 20 rollouts).
#   bash scripts/rlvr_world/eval.sh <eval_id>           e.g. IV0004
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$(dirname "$0")/common.sh"
EID=$1
read -r CKPT SEED < <(python - "$EID" <<'PY'
import sys, os
from pathlib import Path
from sibpo.eval.run import registry_row
r = registry_row(sys.argv[1])
out = Path(os.environ.get("SIBPO_OUT", "outputs"))
if r["method"] == "base":
    ck = "thuml/rt1-world-model-multi-step-base"
elif r["method"] == "rlvr_released":
    ck = "thuml/rt1-world-model-multi-step-rlvr"
else:
    ck = str(out / "runs" / r["training_run_id"] / "merged_ckpt")
seed = r["seed"][1:] if str(r["seed"]).startswith("s") else "0"
print(ck, seed)
PY
)
OUTD="$SIBPO_OUT/videos/$EID"; mkdir -p "$OUTD"
conda run -n vgpt python -m sibpo.integrations.rlvr_world.rt1_eval --wm_path "$CKPT" --dataset_path "$RT1" \
    --n 100 --n_disp 32 --eval_id "$EID" --seed "$SEED"
conda run -n simpler python -m sibpo.integrations.rlvr_world.real2sim --wm_path "$CKPT" --out "$OUTD/real2sim" \
    --eval_id "$EID" --seed "$SEED"
mkdir -p "$SIBPO_OUT/records/_done" && echo ok > "$SIBPO_OUT/records/_done/$EID"
