#!/bin/bash
# One training run of the registry on 4 GPUs, e.g.
#   sbatch --export=RUN_ID=C2B/sibpo/full/G8/u150/s0 scripts/slurm/one_run.sbatch
#SBATCH --job-name=sibpo-run
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source scripts/env.sh
python scripts/11_run_matrix.py --what train --id "${RUN_ID:?set RUN_ID to a registry run_id}"
