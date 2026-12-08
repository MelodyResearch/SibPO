# Inference: several independent futures of one image

[← README](../README.md) · [Training](training.md) · [Evaluation](evaluation.md)

`demo.py` and `sibpo/inference.py` were added for the public release (December 2026). They call the evaluation
path that the benchmarks use (`load_eval_model`, `generate_videos`, `DeploySetting` in `sibpo/eval/generate.py`)
and add no model code. They were not used to produce the paper's results.

## What is loaded

| Mode | How | Meaning |
|---|---|---|
| `adapter` | `--adapter` given | Base model plus a LoRA adapter (run directory, `adapter_model.safetensors` or `final.pt`). The adapter's SHA-256, size, PEFT rank and target modules are written to `metadata.json`. Whether a file is a SibPO checkpoint is not checked by the code. |
| `base` | no `--adapter` | The pretrained model of `configs/models/<model>.yaml`. These are **not** SibPO generations. |
| `tiny` | `--model tiny_cosmos25` (or `tiny_wan22_ti2v`, `tiny_cogvideox15`) | Random miniature weights for CPU smoke tests; the output is noise. |

No SibPO checkpoints are published yet.

## Command line

```bash
python demo.py \
  --image input.png \
  --prompt "An object falls." \
  --model cosmos25_2b \
  --adapter /path/to/sibpo_run \
  --num_samples 4 \
  --seed 17 \
  --output_dir outputs/demo
```

| Option | Default | Notes |
|---|---|---|
| `--model` | `cosmos25_2b` | any key in `configs/models/` (`cosmos25_14b`, `wan22_ti2v_5b`, `cogvideox15_5b_i2v`, `tiny_*`) or a YAML path |
| `--num_samples` | 4 | independent generations of the same input |
| `--seed`, `--batch` | 0, 4 | every sample's initial and step noise is keyed by (seed, batch start, input hash, index); the same seed and batch reproduce the same videos |
| `--height`, `--width`, `--num_frames` | 480×832 for `cosmos25_2b` (`sibpo.inference.INFERENCE_SIZE`, the config's `eval_model` size), otherwise the model config; frames from the model config | multiples of 16; `num_frames = 4k + 1`. The un-adapted Cosmos-2B base model gave colour noise at its training size 256×448 and coherent futures at 480×832 (ZeroGPU test, 2026-12-08); SibPO adapters were not checked at either size |
| `--sampler` | `sde` | `sde` is the training sampler; `ode` is deterministic given the initial noise |
| `--guidance_mult` / `--guidance_abs`, `--noise_mult` | 1, –, 1 | deployment settings of Table S9 |
| `--device`, `--allow_cpu` | CUDA if available | full-size models are refused on CPU unless `--allow_cpu` |

The input image is centre-cropped to the model's aspect ratio and resized exactly as training histories are
(`sibpo.data.histories._resize_crop`). Outputs: `future_00.mp4`, `future_01.mp4`, … and `metadata.json` with the
mode, model, revision, adapter hashes, prompt, input SHA-256, seed, sampler settings, size, frames, device, run
time and peak CUDA memory.

## Python API

```python
from sibpo.inference import SibPOPipeline

pipe = SibPOPipeline.from_config("cosmos25_2b", adapter="/path/to/sibpo_run")
result = pipe("input.png", "An object falls.", num_samples=4, seed=17)
result.videos            # uint8 [4, T, H, W, 3]
result.metadata["mode"]  # "adapter"
result.save("outputs/demo")
```

## Requirements and measured cost

The Cosmos-Predict2.5-2B weights are gated (NVIDIA Open Model License) and load the Qwen2.5-VL text encoder in
addition to the 2B transformer, so a CUDA GPU is required. GPU time and peak memory of this interface have not been
measured yet; `metadata.json` records both for every run. The CPU tests (`python -m pytest -q tests/test_inference.py`)
cover preprocessing, seeding, sibling independence, adapter loading, MP4 output and argument errors with the tiny
models.

## Outcome readouts

The benchmark readouts (landing time, contact, pin counts, …) need benchmark-specific inputs such as object masks
and depth, so `demo.py` reports videos only. A few samples per input do not estimate an outcome probability.
