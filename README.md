# SibPO

**Comparing Each Generation with Independent Siblings Gives Video World Model Post-Training a Proper Objective for Outcome Frequencies**

Xin Li, Yunlong Jia, Yiwen Chen · 2026 · [arXiv:2611.24512](https://arxiv.org/abs/2611.24512)

## Overview

A first frame can admit several physical outcomes. Matching every generation to one recorded continuation can reward a model for always choosing the most common outcome. SibPO trains on repeated generations conditioned on the same history. Each sibling draws its own initial noise and step noise.

## Method

For generation $g$, the other siblings estimate a truncated inverse-frequency weight $\omega_g$ using elementary symmetric polynomials of their disagreements. Agreement with the recorded future is multiplied by this weight. A second term, $\rho_g$, measures agreement with siblings while excluding the comparison partner from the weight estimate. For the discrete-cell estimator with $\lambda=1$, the expected update follows the negative gradient of a divergence minimized at the data frequencies. The baseline is recomputed after leaving out $g$. Algorithm S1 uses one running scale across the batch. See [the reward implementation](sibpo/core/sibling_reward.py), [advantages](sibpo/core/advantages.py) and [the exact objective](sibpo/core/theory.py).

For each training history, the discrete estimator follows these steps.

~~~text
draw G continuations independently from the current policy
read each outcome and compare it with the record and the other siblings
compute each reward as record agreement × inverse-frequency weight − sibling correction
subtract the leave-one-out baseline, apply the batch scale, and detach the advantages
update the policy using the recorded transition log probabilities
~~~

## CPU quick start

From the repository root, install the Python 3.12 CPU environment. The categorical example runs without external data or model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/smoke.txt -e .
python examples/distribution_learning.py
```

### Educational demonstration of distribution learning

A record is drawn from $q=(0.55,0.30,0.15)$. Both policies start at $p=(0.12227,0.27212,0.60561)$. Single-sample matching maximizes the expected agreement $\sum_i p_i q_i$, which favors placing all probability on the most frequent outcome. For the discrete SibPO reward with $\lambda=1$, the expected score update points downhill on a divergence minimized at $p=q$.

Both methods use 160 SGD updates, 160 histories per update, five independent candidates per history and a learning rate of 0.8. This categorical example uses an unscaled advantage and was added for teaching. The video benchmarks use separate training and evaluation pipelines.

```bash
demo_dir=$(mktemp -d)
python examples/distribution_learning.py --compare > "$demo_dir/comparison.log"
python examples/plot_distribution.py "$demo_dir/comparison.log" "$demo_dir/learning.png"
```

| Final total variation distance | Seed 17 | Seed 23 | Seed 41 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| SibPO | 0.011448 | 0.016585 | 0.010049 | 0.012694 ± 0.003441 |
| Single-sample matching | 0.427967 | 0.426399 | 0.425961 | 0.426776 ± 0.001055 |

The figure shows measured checkpoints after 0, 39, 79, 159 and 160 updates. Thin lines show individual seeds, markers show their means, and bars compare final mean probabilities with the target and initialization. Run `python -m pytest -q tests` for the CPU test suite.

### Local training, inference and evaluation

Run the following in Bash. Set absolute storage roots to keep generated inputs and model files outside the checkout. The example creates 40 synthetic histories, takes two optimizer steps on a randomly initialized miniature Wan adapter, reloads the checkpoint, samples four continuations of one validation history and computes its categorical energy score.

```bash
export PYTHONHASHSEED=0
work=$(mktemp -d)
export SIBPO_DATA="$work/data" SIBPO_CKPT="$work/checkpoints" SIBPO_OUT="$work/out"
source scripts/env.sh
python tests/make_tiny_data.py --root "$SIBPO_DATA"
python -m sibpo.train.launch --model tiny_wan22_ti2v --method sibpo_paper_literal --data tiny \
  train.num_updates=2 train.P=2 train.G=4 run.name=quickstart
python examples/evaluate_history.py "$SIBPO_OUT/runs/quickstart"
```

The fixed-seed tiny Wan example produced identical brightness cells for the four siblings. Its centered advantages and gradient norm were zero at both updates. Use the categorical example to observe frequency learning. The tiny-adapter tests also exercise decoding, likelihood recomputation and backpropagation for all three video architectures.

## Repository structure and supported models

| Location | Purpose |
|---|---|
| `sibpo/core/` | Reward, advantage, polynomial estimator, divergence and optional optimizer extensions |
| `sibpo/models/` | Cosmos-Predict2.5-2B/14B, Wan2.2-TI2V-5B and CogVideoX1.5-5B-I2V adapters, stochastic samplers and LoRA I/O |
| `sibpo/train/`, `sibpo/rewards/` | Distributed post-training, supervised trainers and comparison rewards |
| `sibpo/integrations/rlvr_world/` | iVideoGPT post-training, RT-1 evaluation and Real2Sim policy evaluation |
| `sibpo/data/`, `sibpo/readouts/` | History preparation, sampling and outcome extraction |
| `sibpo/eval/`, `sibpo/records/`, `sibpo/analysis/` | Generation, metrics, observation schemas, bootstrap intervals, tables and figures |
| `configs/`, `scripts/` | Model, method and split configuration, experiment registry and launchers |
| `examples/`, `tests/` | Runnable teaching examples and numerical and integration tests |

## Installation and dataset preparation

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

Obtain access to gated weights from their providers. Stage 02 retrieves PISA drops, Physion and the RT-1 split of Open X-Embodiment, plus evaluation benchmarks. Stage 03 generates Kubric throw, bounce and collision scenes. Training manifests retain a single recorded future per history. Stage 04 splits by scene, reserving 10% for validation where applicable. Full transfer runs omit falling histories or one Physion scenario. Official data and checkpoints remain subject to their providers' terms. [PISA](https://github.com/vision-x-nyu/pisa-experiments) · [Physion](https://github.com/cogtoolslab/physics-benchmarking-neurips2021) · [Kubric](https://github.com/google-research/kubric) · [Open X-Embodiment](https://robotics-transformer-x.github.io/)

The Real2Sim branch requires the ten task folders under `$SIBPO_DATA/real2sim_frames` and a user-supplied `$SIBPO_DATA/simpler_real_success_rates.csv` with columns `policy,task,real_success_rate,source`. Use the display names in `POLICY_NAMES` and `TASK_NAMES` and one row for each of 50 pairs. The original frame-selection manifest is unavailable. For video-only preparation, replace stage 06's `--all` with `--kubric --readout_check --physion --calibench --pawbench`. PAWBench and CaliBench use separately authorized judge services. [SIMPLER](https://github.com/simpler-env/SimplerEnv) · [PAWBench](https://github.com/Andrew0613/PAWBench) · [CaliBench](https://github.com/odysseyml/CaliBench)

## Single-GPU training, inference and evaluation

With the video dependencies, prepared manifests, readouts and Cosmos-2B weights available, this command requests one history per update on one CUDA device. The base and trained model are scored on the same validation history. The command and configuration have been checked locally. GPU execution and peak memory remain unverified.

```bash
CUDA_VISIBLE_DEVICES=0 python -m sibpo.train.launch --model cosmos25_2b --method sibpo_paper_literal \
  --data mixture_full train.P=1 train.G=4 train.num_updates=2 train.micro_batch=1 run.name=single_gpu
CUDA_VISIBLE_DEVICES=0 python examples/evaluate_history.py "$SIBPO_OUT/runs/single_gpu" --base
CUDA_VISIBLE_DEVICES=0 python examples/evaluate_history.py "$SIBPO_OUT/runs/single_gpu"
```

## Reproducing paper experiments

**Hardware.** The archived campaign targets two nodes of eight A100-SXM4-80GB cards. A standard training run uses four GPUs in bf16, four histories per update and eight siblings per history. The full schedule uses 150 updates, three seeds (0, 1, 2), rank-64 LoRA and ten stochastic sampling steps at 256 × 448 for 25 frames. Registry jobs can run concurrently within a node. Run IDs specify the model, method, split, group size, updates and seed.

Start with a fresh output root. Install the archived learning rates, KL coefficients and deployment multipliers as configuration. To repeat model selection instead, use stage 10's validation grid and stage 12's spread sweep.

```bash
mkdir -p "$SIBPO_OUT/selection"
cp -n configs/run_settings/*.json "$SIBPO_OUT/selection/"
python scripts/09_build_registry.py
python scripts/11_run_matrix.py --what train --id C2B/sibpo/full/G8/u150/s0 --dry
python scripts/11_run_matrix.py --what train --id C2B/sibpo/full/G8/u150/s0
python -m sibpo.eval.run --eval_id PB0139 PH0049 KU0040 PW0034 SV0040
```

The last line runs the seed-0 Cosmos-2B PisaBench, Physion, Kubric, PAWBench/CaliBench and single-video passes. Record keys fix the checkpoint, split, evaluation seed and deployment setting. Use a separate output root for reduced sample counts. The `--n_gen` debug option writes to the same evaluation ID as the full pass.

| Paper experiment | Example command after preparation |
|---|---|
| Table 1, Flow-GRPO comparison | `python scripts/11_run_matrix.py --what train --id C2B/fgrpo/full/G8/u150/s0`, then `python -m sibpo.eval.run --eval_id PB0076` |
| Table 1, held-out falling | `python scripts/11_run_matrix.py --what train --id C2B/sibpo/no_falling/G8/u150/s0`, then `python -m sibpo.eval.run --eval_id PB0157` |
| Tables S2, S4, S5, other video models | `python scripts/11_run_matrix.py --what train --models W5B CV5B C14B`, then `python scripts/11_run_matrix.py --what eval --models W5B CV5B C14B` |
| Table S3, iVideoGPT and robot policy success | `bash scripts/rlvr_world/run_all.sh` after setting up RT-1, initial frames and reference rates |
| Appendix E, released PISA models | `python scripts/11_run_matrix.py --what eval --models OSP` |
| Full Cosmos-2B matrix, including held-out Physion and continuation runs | `python scripts/11_run_matrix.py --what train --models C2B`, then `python scripts/11_run_matrix.py --what eval --models C2B` |

For two nodes, run the same matrix stage on each node with `--num_nodes 2 --node_rank 0` and `--num_nodes 2 --node_rank 1`, respectively. Both nodes need the same checkout and shared output root. Complete prerequisites on both nodes before starting the next stage. The archived trainer initialized each replica with a different seed. The revised trainer uses a shared model seed and broadcasts trainable parameters before constructing AdamW and EMA. The optimized preset now computes its Winsorization threshold over the global batch. Rollout noise remains keyed by update, history and sibling. Historical per-rank states are unavailable. Distributed numerical equivalence to the paper is an open issue. Use the Slurm single-run wrapper with `RUN_ID` exported and a writable `logs/` directory. The external RLVR-World estimator requires preparation of its bandwidth and presample files before dispatching individual token-model runs.

### Reproducing ablation studies

```bash
python scripts/theory_tables.py
python scripts/11_run_matrix.py --what train --id C2B/sibpo_lam05/full/G8/u150/s0
python -m sibpo.eval.run --eval_id PB0166
python scripts/11_run_matrix.py --what train --id C2B/sibpo_sharednoise/full/G8/u150/s0
python -m sibpo.eval.run --eval_id PB0196
```

The registry also covers group size and restart (S1), other-history partners, mean-of-others and group standard deviation (S6), noise replay (S7), readout flips (S8) and sampler/guidance (S9). Stage 09 writes training and evaluation CSVs under `$SIBPO_OUT/records`. Inspect these for all seeds, dependencies and IDs. Compare optional training extensions when interpreting ablations. Most variant presets disable the extensions enabled by the main `sibpo` preset.

```bash
python scripts/appendix_gamma_u.py
python scripts/appendix_judge_agreement.py agreement
python scripts/appendix_judge_agreement.py annotate
# After independently completing the annotation sheets:
python scripts/appendix_judge_agreement.py merge
python scripts/13_make_tables.py
python scripts/14_make_figures.py
```

Use the unrounded entries in `tables/cells.csv`, identified by table, model, method, setting and metric, for comparisons. The LaTeX exporter groups some results differently from the paper's numbering. Some qualitative panels require selected evaluation videos and manual composition.

## Reproducibility status

Two presets are available. `sibpo_paper_literal` disables the optional training extensions and is the closest archived video preset to Algorithm S1. Its running scale uses the current batch on the first update and advantages are clipped at 5. The registry dispatches `sibpo`, which also enables kernel shaping, order warmup, scaled likelihood ratios, dual clipping, EMA and an advantage-weighted flow-matching loss. The available records establish the registry mapping and selected learning rates. They do not identify the exact historical executable or resolve whether all extensions were active in the reported runs.

| Check | Evidence |
|---|---|
| Equations, sampling and gradient flow | CPU numerical tests cover polynomial weights, reward subtraction, leave-one-out estimates and gradients. An independent finite difference checks the expected score gradient. |
| Small-model end-to-end pipeline | CPU tests exercise miniature Cosmos, Wan and CogVideoX adapters, training, decoding and checkpoint output. Two CPU/Gloo replicas agreed exactly at initialization and after each of two optimizer steps, including Adam moments. |
| Evaluation from existing observations | The archived observations regenerated 1,337 metric cells and 16 confidence intervals. Table 1 agrees at the printed precision. Comparisons at the printed precision found four differing robot-metric entries in Table S3 and one CaliBench entry in Table S4. Appendix correlations for Real2Sim centrality and two PisaBench models also differ at the reported precision. This check uses existing samples. |
| Full GPU campaign | The registry reconstructs 555 training and 1,428 evaluation tasks. Pretrained-weight runs, CUDA/NCCL training and fresh end-to-end paper metrics await hardware validation. |

## Citation

```bibtex
@misc{li2026sibpo,
  title  = {Comparing Each Generation with Independent Siblings Gives Video World Model Post-Training a Proper Objective for Outcome Frequencies},
  author = {Xin Li and Yunlong Jia and Yiwen Chen},
  year   = {2026},
  eprint = {2611.24512},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```

## Acknowledgements and license

The SibPO objective and estimator are implemented in this repository. Video adapters use Diffusers, Transformers and PEFT. The autoregressive experiments integrate an external RLVR-World checkout. Dataset preparation and judging use the benchmark authors' implementations. Acquire external software, data and weights from their respective maintainers under the applicable terms. The integration includes [upstream license notices](THIRD_PARTY_NOTICES.md). [RLVR-World](https://github.com/thuml/RLVR-World) · [Diffusers](https://github.com/huggingface/diffusers) · [PEFT](https://github.com/huggingface/peft)

The repository awaits a license decision from the code rights holders. External components retain their respective licenses.
