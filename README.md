<div align="center">

# SibPO

### Comparing Each Generation with Independent Siblings Gives Video World Model Post-Training a Proper Objective for Outcome Frequencies

[Xin Li](https://xin-li-research.vercel.app/)<sup>1</sup> · Yunlong Jia<sup>2</sup> · Yiwen Chen<sup>3</sup>

<sup>1</sup>University of Southern California · <sup>2</sup>Meta · <sup>3</sup>Shanghai University of Sport

[Project Page](https://xin-li-research.vercel.app/projects/sibpo.html) · [Paper](https://arxiv.org/abs/2611.24512) · [HF Paper](https://huggingface.co/papers/2611.24512) · [Demo](https://huggingface.co/spaces/Melodyyy22/SibPO) · [Research Video](https://xin-li-research.vercel.app/assets/sibpo/research-video/sibpo_research_video_1080p.mp4)

<br>

<a href="https://xin-li-research.vercel.app/projects/sibpo.html"><img src="assets/teaser.gif" width="100%" alt="Theoretical illustration: one observation branching into futures where a cloth touches or misses a block; then the landing-time distributions of the shoe input from the evaluation records"></a>

<sub>Excerpt of the research video. First: a theoretical illustration (a simulated toy scene, not model output) of one observation with several possible futures.
Then: landing-time distributions of the PisaBench shoe input (frame_id 0) from the evaluation records of Cosmos-Predict2.5-2B, 1,000 simulator draws vs 128 generations per method; no video is archived for that input.</sub>

</div>

Model weights and live inference are not released yet. The [Recorded Experiment Explorer](https://huggingface.co/spaces/Melodyyy22/SibPO) browses archived evaluation results (no generation, no weights); `demo.py` runs locally with your own GPU ([Inference](#inference)).

**Contents:** [Overview](#overview) · [Updates](#updates) · [Quick start](#quick-start) · [Inference](#inference) · [Installation](#installation) · [Dataset preparation](#dataset-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Reproducibility](#reproducibility-status) · [Documentation](#documentation) · [Citation](#citation) · [License](#acknowledgements-and-license)

---

## Overview

A first frame can admit several physical outcomes. Matching every generation to one recorded continuation can reward a model for always choosing the most common outcome. SibPO trains on repeated generations conditioned on the same history. Each sibling draws its own initial noise and step noise.

<p align="center"><img src="assets/figure1.jpg" width="62%" alt="Figure 1 of the paper"></p>

<p align="center"><sub>Figure 1 of the paper. Flow-GRPO compares each generation only with the recorded future; SibPO also compares it with its siblings, so the rarer outcome is kept. Five samples per method are illustrative.</sub></p>

### Method

For generation $g$, the other siblings estimate a truncated inverse-frequency weight $\omega_g$ using elementary symmetric polynomials of their disagreements. Agreement with the recorded future is multiplied by this weight. A second term, $\rho_g$, measures agreement with siblings while excluding the comparison partner from the weight estimate. For the discrete-cell estimator with $\lambda=1$, the expected update follows the negative gradient of a divergence minimized at the data frequencies. The baseline is recomputed after leaving out $g$. Algorithm S1 uses one running scale across the batch. See [the reward implementation](sibpo/core/sibling_reward.py), [advantages](sibpo/core/advantages.py) and [the exact objective](sibpo/core/theory.py).

<p align="center"><img src="assets/figure2.jpg" width="100%" alt="Figure 2 of the paper: overview of SibPO on one training group"></p>

For each training history, the discrete estimator follows these steps.

~~~text
draw G continuations independently from the current policy
read each outcome and compare it with the record and the other siblings
compute each reward as record agreement × inverse-frequency weight − sibling correction
subtract the leave-one-out baseline, apply the batch scale, and detach the advantages
update the policy using the recorded transition log probabilities
~~~

## Updates

- **Dec 2026**: Inference interface (`demo.py`, `sibpo/inference.py`), [project page](https://xin-li-research.vercel.app/projects/sibpo.html), [video gallery](https://xin-li-research.vercel.app/projects/sibpo-demo.html), research video and [Recorded Experiment Explorer](https://huggingface.co/spaces/Melodyyy22/SibPO) (archived results, no inference).
- **Dec 2026**: Research code release [v0.1.0](https://github.com/MelodyResearch/SibPO/releases/tag/v0.1.0).
- **Nov 2026**: Paper on [arXiv](https://arxiv.org/abs/2611.24512) (v2, 30 Nov 2026).

## Quick start

### CPU quick start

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

## Inference

`demo.py` samples several independent futures of one image and writes one MP4 per sample plus `metadata.json` (model, adapter hash, seed, settings, run time). It was added for the release and wraps the evaluation path of `sibpo/eval/generate.py`.

```bash
python demo.py --image input.png --prompt "An object falls." --model cosmos25_2b \
  --adapter /path/to/sibpo_run --num_samples 4 --seed 17 --output_dir outputs/demo
```

```python
from sibpo.inference import SibPOPipeline
pipe = SibPOPipeline.from_config("cosmos25_2b", adapter="/path/to/sibpo_run")
result = pipe("input.png", "An object falls.", num_samples=4, seed=17)
result.save("outputs/demo")
```

Without `--adapter` the videos come from the base model, not from SibPO. For `cosmos25_2b` the interface samples at 480×832 by default, the evaluation size of `configs/models/cosmos25_2b.yaml`; training keeps 256×448. In a test of the un-adapted base model on a ZeroGPU slice (2026-12-08), 256×448 gave colour noise after the conditioning frame and 480×832 gave coherent futures. This was checked only for the base model, not for any SibPO checkpoint; `--height` and `--width` select another size. `--model tiny_cosmos25` runs a random miniature model on CPU as a smoke test. Options, reproducibility of the noise and requirements: [docs/inference.md](docs/inference.md).

## Installation

The examples and CPU tests run with Python 3.12 and `requirements/smoke.txt`. The video models need Linux with CUDA; GPU execution of the full stack awaits hardware validation ([Reproducibility status](#reproducibility-status)). The full stack uses separate environments for the video, token-model, simulator and released-PISA stacks; see [docs/installation.md](docs/installation.md).

```bash
source scripts/env.sh   # set absolute SIBPO_DATA, SIBPO_CKPT and SIBPO_OUT first
bash scripts/00_setup.sh
conda activate sibpo
bash scripts/01_download_weights.sh
```

## Dataset preparation

Stages 02–06 download PISA drops, Physion, the RT-1 split of Open X-Embodiment and the evaluation benchmarks, generate Kubric scenes, split histories by scene and build readouts and reference records. Training manifests retain a single recorded future per history. Gated weights and datasets remain subject to their providers' terms. Commands and the Real2Sim requirements: [docs/installation.md](docs/installation.md#dataset-preparation).

## Training

Training runs are addressed by registry IDs such as `C2B/sibpo/full/G8/u150/s0` (model, method, split, group size, updates, seed). The archived campaign targets two nodes of eight A100-SXM4-80GB cards; a standard run uses four GPUs in bf16, four histories per update, eight siblings per history, 150 updates, rank-64 LoRA and ten stochastic sampling steps at 256 × 448 for 25 frames.

```bash
python scripts/09_build_registry.py
python scripts/11_run_matrix.py --what train --id C2B/sibpo/full/G8/u150/s0
```

Single-GPU commands, archived run settings, multi-node notes and ablations: [docs/training.md](docs/training.md).

## Evaluation

```bash
python -m sibpo.eval.run --eval_id PB0139 PH0049 KU0040 PW0034 SV0040
```

This runs the seed-0 Cosmos-2B PisaBench, Physion, Kubric, PAWBench/CaliBench and single-video passes. The commands for every paper table, appendix analyses and figure scripts are in [docs/evaluation.md](docs/evaluation.md).

## Repository structure and supported models

| Location | Purpose |
|---|---|
| `sibpo/core/` | Reward, advantage, polynomial estimator, divergence and optional optimizer extensions |
| `sibpo/models/` | Cosmos-Predict2.5-2B/14B, Wan2.2-TI2V-5B and CogVideoX1.5-5B-I2V adapters, stochastic samplers and LoRA I/O |
| `sibpo/train/`, `sibpo/rewards/` | Distributed post-training, supervised trainers and comparison rewards |
| `sibpo/integrations/rlvr_world/` | iVideoGPT post-training, RT-1 evaluation and Real2Sim policy evaluation |
| `sibpo/data/`, `sibpo/readouts/` | History preparation, sampling and outcome extraction |
| `sibpo/eval/`, `sibpo/records/`, `sibpo/analysis/` | Generation, metrics, observation schemas, bootstrap intervals, tables and figures |
| `sibpo/inference.py`, `demo.py` | Release inference interface (added after the paper experiments) |
| `configs/`, `scripts/` | Model, method and split configuration, experiment registry and launchers |
| `examples/`, `tests/` | Runnable teaching examples and numerical and integration tests |

## Reproducibility status

Two presets are available. `sibpo_paper_literal` disables the optional training extensions and is the closest archived video preset to Algorithm S1. Its running scale uses the current batch on the first update and advantages are clipped at 5. The registry dispatches `sibpo`, which also enables kernel shaping, order warmup, scaled likelihood ratios, dual clipping, EMA and an advantage-weighted flow-matching loss. The available records establish the registry mapping and selected learning rates. They do not identify the exact historical executable or resolve whether all extensions were active in the reported runs.

| Check | Evidence |
|---|---|
| Equations, sampling and gradient flow | CPU numerical tests cover polynomial weights, reward subtraction, leave-one-out estimates and gradients. An independent finite difference checks the expected score gradient. |
| Small-model end-to-end pipeline | CPU tests exercise miniature Cosmos, Wan and CogVideoX adapters, training, decoding and checkpoint output. Two CPU/Gloo replicas agreed exactly at initialization and after each of two optimizer steps, including Adam moments. |
| Evaluation from existing observations | The archived observations regenerated 1,337 metric cells and 16 confidence intervals. Table 1 agrees at the printed precision. Comparisons at the printed precision found four differing robot-metric entries in Table S3 and one CaliBench entry in Table S4. Appendix correlations for Real2Sim centrality and two PisaBench models also differ at the reported precision. This check uses existing samples. |
| Full GPU campaign | The registry reconstructs 555 training and 1,428 evaluation tasks. Pretrained-weight runs, CUDA/NCCL training and fresh end-to-end paper metrics await hardware validation. |

Distributed numerical equivalence to the paper is an open issue ([docs/training.md](docs/training.md#multiple-nodes)). The historical environment lock and the original Real2Sim frame-selection manifest are unavailable.

## Documentation

| Document | Contents |
|---|---|
| [docs/installation.md](docs/installation.md) | CPU and full-stack environments, dataset preparation, Real2Sim inputs |
| [docs/inference.md](docs/inference.md) | `demo.py` options, Python API, base / adapter / tiny modes, output metadata |
| [docs/training.md](docs/training.md) | Single-GPU run, paper training matrix, multi-node notes, ablations |
| [docs/evaluation.md](docs/evaluation.md) | Commands per paper table, appendix analyses, tables and figures |
| [Project page](https://xin-li-research.vercel.app/projects/sibpo.html) | Videos, method figure, reported results, limitations, BibTeX |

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

The repository awaits a license decision from the code rights holders. External components retain their respective licenses. The figures in `assets/` come from the paper; the teaser is an excerpt of the research video: a labelled theoretical illustration and statistics computed from the evaluation records.
