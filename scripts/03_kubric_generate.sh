#!/usr/bin/env bash
# Stage 03 - our Kubric data: 4,000 training histories per family (throw / bounce / collide),
# 50 x 3 held-out test scenes with 500 re-simulations each, the 50 PisaBench
# distribution-protocol frames and 60 validation frames of the same protocol (spread matching).  Embarrassingly parallel: one container per scene.
#   JOBS=64 bash scripts/03_kubric_generate.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
JOBS="${JOBS:-32}"
OUT=/data/kubric
run() { docker run --rm -v "$SIBPO_ROOT":/code -v "$SIBPO_DATA":/data kubricdockerhub/kubruntu \
          python3 /code/sibpo/data/kubric_worker.py "$@"; }
export -f run; export SIBPO_ROOT SIBPO_DATA OUT
{
  for fam in throw bounce collide; do
    for i in $(seq 0 3599); do echo "--family $fam --index $i --split train --out $OUT"; done
    for i in $(seq 0 399);  do echo "--family $fam --index $i --split val   --out $OUT"; done
    for i in $(seq 0 49);   do echo "--family $fam --index $i --split test  --out $OUT --resim 500"; done
  done
  for i in $(seq 0 49); do echo "--family pisadist --index $i --split test --out $OUT"; done
  for i in $(seq 0 59); do echo "--family pisadist --index $i --split val  --out $OUT"; done   # spread matching
} | xargs -P "$JOBS" -I{} bash -c 'f=$(echo {} | awk "{print \$2\"/\"\$6\"/\"}")$(printf %05d $(echo {} | awk "{print \$4}")); \
        [ -f "$SIBPO_DATA/kubric/$f/meta.json" ] || run {}'
echo "kubric done"
