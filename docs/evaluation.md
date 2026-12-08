# Evaluation

[← README](../README.md) · [Training](training.md) · [Installation](installation.md)

Evaluations are addressed by registry IDs (for example `PB0139`: Cosmos-2B, SibPO, full data, G = 8, 150 updates,
seed 0, PisaBench). `python -m sibpo.eval.run --eval_id <ID>` generates the videos once with
`sibpo/eval/generate.py`, stores them as uint8 `npz` under `$SIBPO_OUT/videos/<eval_id>/<benchmark>/` and scores
them with the benchmark readouts and judges.

## Paper experiments

| Paper experiment | Example command after preparation |
|---|---|
| Table 1, Flow-GRPO comparison | `python scripts/11_run_matrix.py --what train --id C2B/fgrpo/full/G8/u150/s0`, then `python -m sibpo.eval.run --eval_id PB0076` |
| Table 1, held-out falling | `python scripts/11_run_matrix.py --what train --id C2B/sibpo/no_falling/G8/u150/s0`, then `python -m sibpo.eval.run --eval_id PB0157` |
| Tables S2, S4, S5, other video models | `python scripts/11_run_matrix.py --what train --models W5B CV5B C14B`, then `python scripts/11_run_matrix.py --what eval --models W5B CV5B C14B` |
| Table S3, iVideoGPT and robot policy success | `bash scripts/rlvr_world/run_all.sh` after setting up RT-1, initial frames and reference rates |
| Appendix E, released PISA models | `python scripts/11_run_matrix.py --what eval --models OSP` |
| Full Cosmos-2B matrix, including held-out Physion and continuation runs | `python scripts/11_run_matrix.py --what train --models C2B`, then `python scripts/11_run_matrix.py --what eval --models C2B` |

## Appendix analyses, tables and figures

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

## Deployment settings

`sibpo.eval.generate.DeploySetting` selects the sampler (`sde`, the training sampler, or `ode`), the guidance
multiplier `w = guidance_mult · w0` (or an absolute `guidance_abs`) and the sampler noise multiplier used by the
spread-matched controls. The same settings are exposed by `demo.py` ([inference](inference.md)).
