#!/usr/bin/env bash
# Every iVideoGPT entry of the registry (Table S3 / App. E): 21 training runs, 25 evaluation passes.
# The same jobs are also scheduled by scripts/11_run_matrix.py --models IVG.
set -euo pipefail
D=$(dirname "$0")
source $D/../env.sh
bash $D/estimate.sh l2; bash $D/estimate.sh l1_lpips
for s in 0 1 2; do
  for m in rlvr_retrained sibpo sibpo_l1lpips divgrpo dphrl sft dynboost; do bash $D/train.sh $m $s "IVG/$m/rt1/G8/u150/s$s"; done
done
for e in $(python -c "from sibpo.records.io import load; import os; ev=load('registry_evaluations', os.path.join(os.environ.get('SIBPO_OUT','outputs'),'records')); print(' '.join(ev[ev.model=='IVG'].eval_id))"); do
  bash $D/eval.sh "$e"
done
