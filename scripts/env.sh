# Source this file in every shell:  source scripts/env.sh
# Edit the three roots once; everything else derives from them.
export SIBPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SIBPO_DATA="${SIBPO_DATA:-$SIBPO_ROOT/data}"          # ~2.5 TB (videos, clips, generations)
export SIBPO_CKPT="${SIBPO_CKPT:-$SIBPO_ROOT/checkpoints}"   # ~400 GB (base models, judges)
export SIBPO_OUT="${SIBPO_OUT:-$SIBPO_ROOT/outputs}"         # ~1.5 TB (runs, eval videos, tables)
export HF_HOME="${HF_HOME:-$SIBPO_CKPT/hf_home}"
export PYTHONPATH="$SIBPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export COTRACKER3_CKPT="${COTRACKER3_CKPT:-$SIBPO_CKPT/cotracker3/scaled_offline.pth}"
export SAM2_CKPT="${SAM2_CKPT:-$SIBPO_CKPT/sam2/sam2.1_hiera_large.pt}"
export SAM2_CFG="${SAM2_CFG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
export PISA_ROOT="${PISA_ROOT:-$SIBPO_ROOT/third_party/pisa-experiments}"
export SLOTFORMER_ROOT="${SLOTFORMER_ROOT:-$SIBPO_ROOT/third_party/SlotFormer}"
export TOKENIZERS_PARALLELISM=false
# judges of PAWBench (Gemini 3.5 Flash via OpenRouter) and CaliBench (Gemini): set your keys
# export OPENROUTER_API_KEY=...
# export GEMINI_API_KEY=...
# export WANDB_PROJECT=sibpo   # optional logging
