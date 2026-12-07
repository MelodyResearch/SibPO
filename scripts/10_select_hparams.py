"""Stage 10 - per method, once: pick lr in {1e-5, 3e-5} and KL weight in {0.01, 0.04} on the
validation split (10% of training scenes) with Cosmos-2B, seed 0, full mixture; every video
model uses the selected values (Appendix B: "Each method selects its KL weight ... once").
Variants share the selection of their parent method (sibpo_* -> sibpo, fgrpo_judge* -> fgrpo;
see sibpo.records.codes.hparam_source).

Criterion: mean energy score of the training readout cells on validation histories
(E 1[X != Y] - 1/2 E 1[X != X'], a proper score with one recorded future per history),
16 generations x 32 validation histories per family.  The winner is written to
$SIBPO_OUT/selection/video__<method code>.json (see above).

The winning grid run is copied to C2B/<method>/full/G8/u150/s0 (seed 0 of the main matrix).
Re-run scripts/09_build_registry.py afterwards.

    python scripts/10_select_hparams.py --methods sibpo fgrpo --train     # 4 grid runs per method (4 GPUs each)
    python scripts/10_select_hparams.py --select
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.config import load_config, to_dict  # noqa: E402
from sibpo.data.histories import build_mixture, history_tensor  # noqa: E402
from sibpo.eval.generate import load_eval_model  # noqa: E402
from sibpo.eval.stats import energy_score_cells  # noqa: E402
from sibpo.models.base import HistoryBatch  # noqa: E402
from sibpo.readouts.video_readouts import build_readout  # noqa: E402

GRID = list(itertools.product([1e-5, 3e-5], [0.01, 0.04]))
OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))


def name(model, method, lr, kl):
    return f"selection/{model}/{method}/lr{lr:g}_kl{kl:g}"


@torch.no_grad()
def validate(run_dir: Path, device, n_hist=32, n_gen=16) -> float:
    cfg = load_config_from_run(run_dir)
    wm = load_eval_model(to_dict(cfg.model), str(run_dir / "final.pt"), device)
    pool = build_mixture(to_dict(cfg.data.manifests), list(cfg.data.get("exclude_families", [])), [], split="val")
    rng = np.random.default_rng(0)
    scores = []
    for fam in sorted({h.family for h in pool}):
        hs = [h for h in pool if h.family == fam]
        ro = build_readout(fam, device, to_dict(cfg.readout))
        for h in rng.choice(hs, size=min(n_hist, len(hs)), replace=False):
            n_pix = 4 * (h.num_cond_latent_frames - 1) + 1
            f = history_tensor(h, wm.height, wm.width, n_pix, h.meta.get("play_fps", wm.fps))
            vids = wm.generate(HistoryBatch([h.hid], f[None], [h.prompt], h.num_cond_latent_frames), n_gen, seed="val")
            cells = ro(vids, [h.meta] * n_gen).cells.numpy()
            scores.append(energy_score_cells(cells, int(h.meta["record_cell"])))
    return float(np.mean(scores))


def load_config_from_run(run_dir):
    from omegaconf import OmegaConf
    return OmegaConf.load(run_dir / "config.yaml")


def main():
    from sibpo.records.codes import METHODS, SELECTED_METHODS
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=[m for m in SELECTED_METHODS], help="method codes")
    ap.add_argument("--train", action="store_true", help="launch the 4 grid runs per method (4 GPUs each, sequential)")
    ap.add_argument("--select", action="store_true", help="validate finished grid runs and write the selections")
    a = ap.parse_args()
    model = "cosmos25_2b"
    if a.train:
        for code in a.methods:
            m = METHODS[code].config
            for lr, kl in GRID:
                rn = name("C2B", code, lr, kl)
                if (OUT / "runs" / rn / "DONE").exists():
                    continue
                pre = []
                if code == "dphrl":
                    pre = [[sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", "scripts/08_dph_presample.py",
                            "--model", model, "--data", "mixture_full", "--seed", "0"]]
                cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", "-m", "sibpo.train.launch",
                       "--model", model, "--method", m, "--data", "mixture_full",
                       f"train.lr={lr}", f"train.kl_beta={kl}", "train.seed=0", f"run.name={rn}", *METHODS[code].overrides]
                for c in pre + [cmd]:
                    subprocess.run(c, cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    if a.select:
        device = torch.device("cuda")
        sel_dir = OUT / "selection"
        sel_dir.mkdir(parents=True, exist_ok=True)
        for code in a.methods:
            res = {}
            for lr, kl in GRID:
                rd = OUT / "runs" / name("C2B", code, lr, kl)
                if (rd / "DONE").exists():
                    res[(lr, kl)] = validate(rd, device)
            if not res:
                continue
            (lr, kl), best = min(res.items(), key=lambda kv: kv[1])
            (sel_dir / f"video__{code}.json").write_text(json.dumps(
                {"lr": lr, "kl_beta": kl, "val_energy": best,
                 "grid": {f"lr{k[0]:g}_kl{k[1]:g}": v for k, v in res.items()}}, indent=2))
            # reuse the winning grid run as the seed-0 run of the main matrix
            dst = OUT / "runs" / "C2B" / code / "full" / "G8" / "u150" / "s0"
            if not dst.exists():
                shutil.copytree(OUT / "runs" / name("C2B", code, lr, kl), dst)
                fix = OmegaConf.load(dst / "config.yaml")
                fix.run.name = "C2B/" + code + "/full/G8/u150/s0"
                OmegaConf.save(fix, dst / "config.yaml")
                from sibpo.records.io import RecordWriter, load
                logs = load("training_logs", OUT / "records")
                logs = logs[logs.run_id == name("C2B", code, lr, kl)].assign(run_id=fix.run.name)
                if len(logs):
                    RecordWriter(OUT / "records").write("training_logs", logs, shard=fix.run.name)
            print(f"{code}: lr={lr:g} kl={kl:g} (val energy {best:.4f})")


if __name__ == "__main__":
    main()
