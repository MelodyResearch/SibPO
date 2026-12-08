# Installation and dataset preparation

[← README](../README.md)

## CPU environment (examples, tests, tiny models)

From the repository root, install the Python 3.12 CPU environment. The categorical example runs without external data or model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/smoke.txt -e .
```

`requirements/smoke.txt` pins every package used by the CPU tests, including `tests/test_inference.py`.

## Full stack

For the full stack, use a dedicated Linux CUDA environment, Bash, Conda, Docker, Git, wget, unzip and the Google Cloud CLI. Set absolute `SIBPO_DATA`, `SIBPO_CKPT` and `SIBPO_OUT` on shared storage before sourcing `scripts/env.sh`. The setup script installs separate environments for the video, token-model, simulator and released-PISA stacks. Most external dependencies follow upstream branches. The historical environment lock is unavailable.

```bash
source scripts/env.sh
bash scripts/00_setup.sh
conda activate sibpo
bash scripts/01_download_weights.sh
bash scripts/02_download_data.sh
bash scripts/03_kubric_generate.sh
python scripts/04_prepare_histories.py --all
torchrun --nproc_per_node 4 scripts/05_build_readouts.py --step records
python scripts/05_build_readouts.py --step edges
python scripts/05_build_readouts.py --step physion_judge
python scripts/06_build_reference_records.py --all
```

## Dataset preparation

Obtain access to gated weights from their providers. Stage 02 retrieves PISA drops, Physion and the RT-1 split of Open X-Embodiment, plus evaluation benchmarks. Stage 03 generates Kubric throw, bounce and collision scenes. Training manifests retain a single recorded future per history. Stage 04 splits by scene, reserving 10% for validation where applicable. Full transfer runs omit falling histories or one Physion scenario. Official data and checkpoints remain subject to their providers' terms. [PISA](https://github.com/vision-x-nyu/pisa-experiments) · [Physion](https://github.com/cogtoolslab/physics-benchmarking-neurips2021) · [Kubric](https://github.com/google-research/kubric) · [Open X-Embodiment](https://robotics-transformer-x.github.io/)

The Real2Sim branch requires the ten task folders under `$SIBPO_DATA/real2sim_frames` and a user-supplied `$SIBPO_DATA/simpler_real_success_rates.csv` with columns `policy,task,real_success_rate,source`. Use the display names in `POLICY_NAMES` and `TASK_NAMES` and one row for each of 50 pairs. The original frame-selection manifest is unavailable. For video-only preparation, replace stage 06's `--all` with `--kubric --readout_check --physion --calibench --pawbench`. PAWBench and CaliBench use separately authorized judge services. [SIMPLER](https://github.com/simpler-env/SimplerEnv) · [PAWBench](https://github.com/Andrew0613/PAWBench) · [CaliBench](https://github.com/odysseyml/CaliBench)
