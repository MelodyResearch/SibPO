#!/usr/bin/env bash
# Stage 02 - every public dataset / benchmark.
set -euo pipefail
source "$(dirname "$0")/env.sh"
R="$SIBPO_DATA/raw"; mkdir -p "$R"

# ---- PISA: simulated drops (training), PisaBench real + sim ----------------
huggingface-cli download nyu-visionx/pisa-experiments --repo-type dataset --local-dir "$R/pisa_hf" \
    --include "training_data/*" "pisabench/*"
mkdir -p "$R/pisa"; unzip -qo "$R/pisa_hf/training_data/psft.zip" -d "$R/pisa/psft"
unzip -qo "$R/pisa_hf/pisabench/real.zip" -d "$SIBPO_DATA/pisabench_raw"
unzip -qo "$R/pisa_hf/pisabench/sim.zip"  -d "$SIBPO_DATA/pisabench_sim"
# PISA protocol: real videos -> 256 x 256 (convert_resolution.py) + ground-truth SAM 2 masks (generate_mask.py)
python - <<'PY'
import json, os, glob
D = os.environ["SIBPO_DATA"]
clips = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(D, "pisabench_raw", "**", "clip_info.json"), recursive=True))
dst = [os.path.join(D, "pisabench", "real_256", f"{i:04d}") for i in range(len(clips))]
open(os.path.join(D, "pisa_convert.jsonl"), "w").write("\n".join(
    json.dumps({"src_video": s, "dst_video": d, "resolution": 256}) for s, d in zip(clips, dst)))
open(os.path.join(D, "pisa_masks.jsonl"), "w").write("\n".join(
    json.dumps({"video": d, "annotation": os.path.join(d, "clip_info.json"), "mask": os.path.join(d, "mask.npz")}) for d in dst))
PY
(cd third_party/pisa-experiments \
  && python data_processing/convert_resolution.py --config_file "$SIBPO_DATA/pisa_convert.jsonl" --is_real \
  && python data_processing/generate_mask.py --config_file "$SIBPO_DATA/pisa_masks.jsonl")

# ---- Physion v1 (HDF5 readout-training + testing per scenario, labels, humans) ---
P="$R/physion"; mkdir -p "$P"; cd "$P"
S3=https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com
for sc in Dominoes Support Collide Contain Drop Link Drape; do
  wget -nc "$S3/${sc}_readout_training_HDF5s.tar.gz" && tar xzf "${sc}_readout_training_HDF5s.tar.gz"
  wget -nc "$S3/${sc}_testing_HDF5s.tar.gz"          && tar xzf "${sc}_testing_HDF5s.tar.gz"
done
wget -nc "$S3/Rollreadout_HDF5s.tar.gz" && tar xzf Rollreadout_HDF5s.tar.gz       # Roll readout file name in the official table
wget -nc "$S3/Roll_testing_HDF5s.tar.gz" && tar xzf Roll_testing_HDF5s.tar.gz
wget -nc "$S3/model_human_results.zip" && unzip -qo model_human_results.zip
wget -nc "$S3/manual_stim_evaluation_glitchy_test_stims.txt"
cp "$SIBPO_ROOT/third_party/physion-benchmark/data/readout_labels.csv" .
cd "$SIBPO_ROOT"

# ---- RT-1 (Open X-Embodiment fractal) for iVideoGPT ------------------------
mkdir -p "$R/oxe"
gsutil -m cp -r gs://gdm-robotics-open-x-embodiment/fractal20220817_data "$R/oxe/"
conda run -n vgpt python third_party/RLVR-World/vid_wm/oxe_data_converter.py --dataset_name fractal20220817_data \
    --input_path "$R/oxe" --output_path "$SIBPO_DATA/rt1_npz"

# ---- held-out / single-video benchmarks ------------------------------------
huggingface-cli download Andrew613/PAWBench --repo-type dataset --local-dir "$SIBPO_DATA/pawbench"
mkdir -p "$SIBPO_DATA/physics_iq"
(cd third_party/physics-IQ-benchmark && python physiq/download_physics_iq_data.py --fps 30 --original_physics_iq \
    --benchmark_base_folder "$SIBPO_DATA/physics_iq" && python physiq/download_physics_iq_data.py --fps 16 --original_physics_iq \
    --benchmark_base_folder "$SIBPO_DATA/physics_iq")
# VBench-I2V image suite (crop/7-4) + info json
pip install vbench && python - <<'PY'
import os, subprocess
d = os.path.join(os.environ["SIBPO_DATA"], "vbench_i2v")
os.makedirs(d, exist_ok=True)
from pathlib import Path
suite = Path(d) / "vb"
if not suite.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Vchitect/VBench.git", "vb"], cwd=d, check=True)
import shutil
shutil.copy2(suite / "vbench2_beta_i2v/vbench2_i2v_full_info.json", d)
subprocess.run(["bash", str(suite / "vbench2_beta_i2v/download_data.sh")], cwd=d, check=True)
PY
echo "data done (CaliBench conditioning frames ship with third_party/CaliBench)"
