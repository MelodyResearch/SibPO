#!/usr/bin/env bash
# Stage 01 - every external checkpoint.  Gated repos: accept the licence on the HF page and
# `huggingface-cli login` first (Cosmos: NVIDIA Open Model License).
set -euo pipefail
source "$(dirname "$0")/env.sh"
dl() { huggingface-cli download "$@"; }
mkdir -p "$SIBPO_CKPT"

# ---- video world models -----------------------------------------------------
dl nvidia/Cosmos-Predict2.5-2B --revision diffusers/base/post-trained          # 2B, diffusers format
dl Wan-AI/Wan2.2-TI2V-5B-Diffusers
dl zai-org/CogVideoX1.5-5B-I2V
# 14B: official checkpoint -> diffusers (convert_cosmos_to_diffusers.py, Cosmos-2.5-Predict-Base-14B)
dl nvidia/Cosmos-Predict2.5-14B --include "base/post-trained/*"
dl nvidia/Cosmos-Reason1-7B ; dl Qwen/Qwen2.5-VL-7B-Instruct
if [ ! -d "$SIBPO_CKPT/cosmos25_14b_diffusers" ]; then
  [ -d "$SIBPO_CKPT/diffusers_src" ] || git clone --depth 1 https://github.com/huggingface/diffusers.git "$SIBPO_CKPT/diffusers_src"
  CK=$(python - <<'PY'
from huggingface_hub import snapshot_download
import glob, os
p = snapshot_download("nvidia/Cosmos-Predict2.5-14B", allow_patterns=["base/post-trained/*"])
print(sorted(glob.glob(os.path.join(p, "base/post-trained/*_ema_bf16.pt")))[0])
PY
)
  python "$SIBPO_CKPT/diffusers_src/scripts/convert_cosmos_to_diffusers.py" \
      --transformer_type Cosmos-2.5-Predict-Base-14B --transformer_ckpt_path "$CK" \
      --vae_type wan2.1 --output_path "$SIBPO_CKPT/cosmos25_14b_diffusers" --save_pipeline
fi

# ---- iVideoGPT / RLVR-World (RT-1) -----------------------------------------
dl thuml/rt1-compressive-tokenizer
dl thuml/rt1-world-model-multi-step-base
dl thuml/rt1-world-model-multi-step-rlvr        # 'RLVR-World (released)' row of Table S3

# ---- readouts and judges ---------------------------------------------------
mkdir -p "$SIBPO_CKPT/cotracker3" "$SIBPO_CKPT/sam2" "$SIBPO_CKPT/physion_judge"
wget -nc -O "$SIBPO_CKPT/cotracker3/scaled_offline.pth" https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
wget -nc -O "$SIBPO_CKPT/sam2/sam2.1_hiera_large.pt"   https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
dl facebook/dinov2-base                                   # DiverseGRPO features
dl depth-anything/Depth-Anything-V2-Small-hf              # ORO (Depth)
python -c "import torchvision; torchvision.models.optical_flow.raft_large(weights='DEFAULT')"   # ORO (Flow)
python -c "import lpips; lpips.LPIPS(net='vgg')"          # RLVR-World reward
dl Qwen/Qwen2.5-VL-7B-Instruct                            # Real2Sim success criterion
# SlotFormer Physion weights (STEVE + dVAE): Google Drive folder from SlotFormer/docs/benchmark.md
pip install gdown && (cd third_party/SlotFormer && gdown --folder https://drive.google.com/drive/folders/15y21miKZsAVHOSQEZLbUBWRrsZzcd5QW -O pretrained_dl \
  && unzip -o pretrained_dl/pretrained.zip -d . )

# ---- released checkpoints evaluated in Appendix E (PISA Open-Sora) -------------
huggingface-cli download nyu-visionx/pisa-experiments --repo-type dataset --include "checkpoints/*" --local-dir "$SIBPO_CKPT/pisa_released"

# ---- Real2Sim policies (SimplerEnv) ----------------------------------------
mkdir -p "$SIBPO_CKPT/simpler"
GS=gs://gdm-robotics-open-x-embodiment/open_x_embodiment_and_rt_x_oss
for c in rt_1_tf_trained_for_000400120 rt_1_tf_trained_for_000058240 rt_1_tf_trained_for_000001120; do
  [ -d "$SIBPO_CKPT/simpler/$c" ] || gsutil -m cp -r "$GS/$c" "$SIBPO_CKPT/simpler/"
done
if [ ! -d "$SIBPO_CKPT/simpler/rt_1_x_tf_trained_for_002272480_step" ]; then      # RT-1-X ships as a zip
  gsutil -m cp "$GS/rt_1_x_tf_trained_for_002272480_step.zip" "$SIBPO_CKPT/simpler/"
  (cd "$SIBPO_CKPT/simpler" && unzip -q rt_1_x_tf_trained_for_002272480_step.zip && rm rt_1_x_tf_trained_for_002272480_step.zip)
fi
dl rail-berkeley/octo-base
echo "weights done"
