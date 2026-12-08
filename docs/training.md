# Training

[← README](../README.md) · [Evaluation](evaluation.md) · [Installation](installation.md)

## Single-GPU training, inference and evaluation

With the video dependencies, prepared manifests, readouts and Cosmos-2B weights available, this command requests one history per update on one CUDA device. The base and trained model are scored on the same validation history. The command and configuration have been checked locally. GPU execution and peak memory remain unverified.

```bash
CUDA_VISIBLE_DEVICES=0 python -m sibpo.train.launch --model cosmos25_2b --method sibpo_paper_literal \
  --data mixture_full train.P=1 train.G=4 train.num_updates=2 train.micro_batch=1 run.name=single_gpu
CUDA_VISIBLE_DEVICES=0 python examples/evaluate_history.py "$SIBPO_OUT/runs/single_gpu" --base
CUDA_VISIBLE_DEVICES=0 python examples/evaluate_history.py "$SIBPO_OUT/runs/single_gpu"
```

A finished run directory (`final.pt`, `adapter_config.json`, `adapter_model.safetensors`) can be passed to
`demo.py --adapter` to sample new videos from any image ([inference](inference.md)).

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

The commands for each paper table are listed in [evaluation](evaluation.md#paper-experiments).

### Multiple nodes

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
