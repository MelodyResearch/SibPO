#!/usr/bin/env bash
# Stage 00 - environments + third-party code at pinned commits.
#   conda env "sibpo"  : training / evaluation of the four video models (CUDA 12.4, torch 2.6)
#   conda env "vgpt"   : RLVR-World / iVideoGPT (needs vllm==0.6.3, its own torch)
#   conda env "simpler": SimplerEnv + RT-1 / Octo policies (tensorflow / jax) for Real2Sim
#   Kubric runs in Docker (kubricdockerhub/kubruntu), no conda env needed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SIBPO_ROOT"

clone() {  # clone <url> <dir> <commit|branch>
  [ -d "third_party/$2/.git" ] || git clone --recursive "$1" "third_party/$2"
  if [ -n "${3:-}" ]; then git -C "third_party/$2" fetch --depth 1 origin "$3" 2>/dev/null || true; git -C "third_party/$2" checkout -q "$3"; fi
}
mkdir -p third_party
clone https://github.com/thuml/RLVR-World.git           RLVR-World          e1b8b6f40ca0696919ce9b8dbe965c4153bcf5f1
clone https://github.com/vision-x-nyu/pisa-experiments.git pisa-experiments
clone https://github.com/pairlab/SlotFormer.git         SlotFormer
clone https://github.com/cogtoolslab/physics-benchmarking-neurips2021.git physion-benchmark
clone https://github.com/Andrew0613/PAWBench.git        PAWBench
clone https://github.com/odysseyml/CaliBench.git        CaliBench
clone https://github.com/google-deepmind/physics-IQ-benchmark.git physics-IQ-benchmark
clone https://github.com/simpler-env/SimplerEnv.git     SimplerEnv
clone https://github.com/google-research/kubric.git     kubric
clone https://github.com/yifan123/flow_grpo.git         flow_grpo           # reference implementation (not imported)

# ---- main env --------------------------------------------------------------
if ! conda env list | grep -q "^sibpo "; then
  conda create -y -n sibpo python=3.10
fi
conda run -n sibpo pip install --upgrade pip
conda run -n sibpo pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
conda run -n sibpo pip install "huggingface_hub<1" -r requirements/base.txt
conda run -n sibpo pip install -r requirements/eval.txt
conda run -n sibpo pip install flash-attn --no-build-isolation || echo "flash-attn optional"
conda run -n sibpo pip install "git+https://github.com/facebookresearch/sam2.git" \
                               "git+https://github.com/facebookresearch/co-tracker.git"
conda run -n sibpo pip install -e third_party/physics-IQ-benchmark
conda run -n sibpo pip install -r third_party/PAWBench/requirements.txt
conda run -n sibpo pip install -r third_party/CaliBench/requirements.txt
conda run -n sibpo pip install -e .
# SlotFormer depends on 'nerv' (its authors' training utils)
conda run -n sibpo pip install "git+https://github.com/Wuziyi616/nerv.git"
# PISA's differentiable SAM 2 fork (ORO-Seg) is used in-place from third_party/pisa-experiments/sam2

# ---- RLVR-World / iVideoGPT env --------------------------------------------
if ! conda env list | grep -q "^vgpt "; then conda create -y -n vgpt python=3.10; fi
conda run -n vgpt bash -c "cd third_party/RLVR-World/vid_wm/verl && pip install -e '.[vllm,gpu]' && cd .. && pip install -r requirements.txt"
conda run -n vgpt pip install -e "$SIBPO_ROOT" --no-deps
conda run -n vgpt pip install omegaconf scipy scikit-learn lpips
conda run -n vgpt python -m sibpo.integrations.rlvr_world.patch third_party/RLVR-World

# ---- SimplerEnv (RT-1 / Octo policies) for Real2Sim -------------------------
if ! conda env list | grep -q "^simpler "; then conda create -y -n simpler python=3.10; fi
conda run -n simpler bash -c "cd third_party/SimplerEnv && pip install -e . && pip install tensorflow==2.15.0 tf_agents==0.19.0 'jax[cuda12]' \
    git+https://github.com/octo-models/octo.git"

# ---- PISA (Open-Sora) env, only for Appendix E (released checkpoints) -----------
if ! conda env list | grep -q "^pisa "; then conda create -y -n pisa python=3.10; fi
conda run -n pisa bash -c "cd third_party/pisa-experiments && pip install -r requirements/requirements-cu121.txt && pip install -v -e ."

# ---- Kubric -----------------------------------------------------------------
docker pull kubricdockerhub/kubruntu:latest
echo "setup done"
