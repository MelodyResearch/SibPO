"""Evaluation entry point: one evaluation pass of the registry.

    python -m sibpo.eval.run --eval_id PB0139            # everything resolved from the registry row
    python -m sibpo.eval.run --eval_id PH0238 --n_gen 2  # smoke test with fewer generations

The registry row (records/registry_evaluations) fixes the benchmark, the checkpoint
(training run + update), the deployment setting and the evaluation seed; the pass writes
its observation records under its eval_id.  Video-model passes run here; released PISA
checkpoints (model OSP) and iVideoGPT passes (model IVG) run through their own stacks
(scripts/appendix_released_pisa.sh, scripts/rlvr_world/eval.sh), which write the same
record tables.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from ..config import CONF, to_dict
from ..records.codes import BENCH_FUNCS, DEPLOYMENTS, MODELS
from ..records.io import RecordWriter, load
from .benchmarks import BENCHES, EvalCtx
from .generate import DeploySetting, load_eval_model

# evaluation durations per benchmark (frames at the model fps)
NUM_FRAMES = {"pisabench_dist": 33, "pisabench_real": 33, "physion": 25, "kubric": 25, "pawbench": 49,
              "calibench": 81, "physics_iq": 81, "vbench_i2v": 49, "gamma_u": 33}
OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))


def registry_row(eval_id: str) -> dict:
    ev = load("registry_evaluations", OUT / "records", required=True)
    r = ev[ev.eval_id == eval_id]
    if not len(r):
        raise KeyError(f"{eval_id} not in the registry (scripts/09_build_registry.py)")
    return r.iloc[0].to_dict()


def deployment(row: dict) -> DeploySetting:
    d = DEPLOYMENTS[row["deployment"]]
    if "selected_by" in d:
        sel = OUT / "selection" / "spread_match.json"
        if not sel.exists():
            raise RuntimeError("spread-matched setting not selected yet: run scripts/12_spread_match.py")
        s = json.loads(sel.read_text())["base" if row["method"] == "base_sm" else "fgrpo"]
        return DeploySetting("sde", float(s["guidance_mult"]), None, float(s["noise_mult"]))
    return DeploySetting(d["sampler"], d["guidance_mult"], d["guidance_abs"], d["noise_mult"] if d["sampler"] == "sde" else 1.0)


def resolve_checkpoint(row: dict):
    """-> (model config, lora path or None)."""
    from ..analysis.matrix import checkpoint_for
    key = MODELS[row["model"]]
    trid = row["training_run_id"]
    if not isinstance(trid, str) or "/" not in trid:
        return OmegaConf.load(CONF / "models" / f"{key}.yaml"), None
    rd = OUT / "runs" / trid
    cfg = OmegaConf.load(rd / "config.yaml").model
    rel_ck = checkpoint_for(row)
    lora = rd / rel_ck
    if not lora.exists():
        # Support standard HuggingFace PEFT checkpoint directories (adapter_model.safetensors)
        alt = (rd / "adapter_model.safetensors") if rel_ck == "final.pt" else (rd / f"checkpoint-{int(row['checkpoint_update']):04d}")
        if alt.exists():
            return cfg, str(alt if alt.is_dir() else rd)
        raise FileNotFoundError(f"{lora} (training run not finished?)")
    return cfg, str(lora)


def run_pass(row: dict, n_gen: int | None = None, writer: RecordWriter | None = None, train_res: bool = False):
    if row["model"] in ("OSP", "IVG"):
        raise SystemExit(f"{row['eval_id']}: model {row['model']} is evaluated by its own stack (see module docstring)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg_node, lora = resolve_checkpoint(row)
    mcfg = to_dict(mcfg_node)
    full = OmegaConf.load(CONF / "models" / f"{MODELS[row['model']]}.yaml")
    ev = to_dict(full.get("eval_model", {})) if "eval_model" in full else {}
    ctx = EvalCtx(row["eval_id"], str(row["seed"]), deployment(row), writer or RecordWriter(), row["model"],
                  row["heldout_scenario"] if isinstance(row["heldout_scenario"], str) else None,
                  int(row["checkpoint_update"]))
    out = {}
    for bench in BENCH_FUNCS[row["benchmark"]]:
        H = mcfg["height"] if train_res else ev.get("height", mcfg["height"])
        W = mcfg["width"] if train_res else ev.get("width", mcfg["width"])
        wm = load_eval_model(mcfg, lora, device, H, W, NUM_FRAMES[bench])
        kw = {"n_gen": n_gen} if n_gen and bench in ("pisabench_dist", "physion", "kubric", "pawbench", "calibench") else {}
        out[bench] = BENCHES[bench](wm, ctx, device, **kw)
        print(f"[{row['eval_id']} | {row['model']}/{row['method']} | {bench}] {out[bench]}")
        del wm
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    done = OUT / "records" / "_done"
    done.mkdir(parents=True, exist_ok=True)
    (done / row["eval_id"]).write_text(json.dumps(out, default=str))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_id", required=True, nargs="+")
    ap.add_argument("--n_gen", type=int, default=None)
    ap.add_argument("--train_res", action="store_true", help="evaluate at the training resolution (debug)")
    a = ap.parse_args(argv)
    for e in a.eval_id:
        run_pass(registry_row(e), a.n_gen, train_res=a.train_res)


if __name__ == "__main__":
    main()
