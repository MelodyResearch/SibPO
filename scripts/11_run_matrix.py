"""Stage 11 - run every training run and evaluation pass of the registry on the local GPUs.

16 x A100-80GB = 2 nodes x 8 GPUs (or 1 x 16).  Training runs take 4 GPUs (P = 4 histories,
one 8-sibling group per GPU), evaluation passes take 1 GPU.  Start the same command on
every node; jobs are split by index (job i runs on node i % num_nodes).  Finished jobs are
skipped (run DONE marker / records/_done/<eval_id>), so the command is safe to re-run.

    python scripts/11_run_matrix.py --what train --node_rank 0 --num_nodes 2
    python scripts/11_run_matrix.py --what eval  --node_rank 0 --num_nodes 2
    python scripts/11_run_matrix.py --what eval  --benchmarks PisaBench-distribution --models C2B --dry

Training runs record per-update diagnostics (records/training_logs) and their GPU hours
(written back into registry_training_runs.gpu_hours by --what hours).  iVideoGPT (IVG)
and released PISA (OSP) entries dispatch to their own stacks.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.analysis.matrix import PENDING, train_jobs  # noqa: E402
from sibpo.records.io import RecordWriter, load  # noqa: E402

OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))


def train_done(j) -> bool:
    return (OUT / "runs" / j.run_id / "DONE").exists()


def train_ready(j) -> bool:
    dep = j.depends_on
    return dep is None or (OUT / "runs" / dep / "DONE").exists()


def eval_done(r: dict) -> bool:
    return (OUT / "records" / "_done" / r["eval_id"]).exists()


def eval_ready(r: dict) -> bool:
    from sibpo.analysis.matrix import checkpoint_for
    if str(r["deployment"]).startswith("sm_") and not (OUT / "selection" / "spread_match.json").exists():
        return False
    trid = r["training_run_id"]
    if not isinstance(trid, str) or "/" not in trid:
        return True
    return (OUT / "runs" / trid / checkpoint_for(r)).exists()


def train_commands(j, gpus, port) -> list[list[str]]:
    r = j.r
    if r["model"] == "IVG":
        return [["bash", "scripts/rlvr_world/train.sh", r["method"], r["seed"][1:], r["run_id"]]]
    if r["kl_weight"] == PENDING:
        raise RuntimeError(f"{r['run_id']}: hyper-parameters not selected yet (stage 10), re-run stage 09 afterwards")
    tr = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={len(gpus)}", f"--master_port={port}"]
    cmds = []
    if r["method"] == "dphrl":
        from sibpo.records.codes import MODELS, data_config
        cmds.append(tr + ["scripts/08_dph_presample.py", "--model", MODELS[r["model"]], "--data", data_config(r["data_regime"]),
                          "--seed", r["seed"][1:], f"train.G={r['group_size']}", f"train.P={r['histories_per_update']}",
                          f"train.num_updates={r['updates']}"])
    cmds.append(tr + j.cli())
    return cmds


def eval_commands(r: dict) -> list[list[str]]:
    if r["model"] == "IVG":
        return [["bash", "scripts/rlvr_world/eval.sh", r["eval_id"]]]
    if r["model"] == "OSP":
        return [["bash", "scripts/appendix_released_pisa.sh", r["eval_id"]]]
    return [[sys.executable, "-m", "sibpo.eval.run", "--eval_id", r["eval_id"]]]


def record_gpu_hours():
    """Fill registry_training_runs.gpu_hours from each run's own wall clock (log elapsed x GPUs)."""
    tr = load("registry_training_runs", OUT / "records", required=True)
    for i, r in tr.iterrows():
        f = OUT / "runs" / r["run_id"] / "log.jsonl"
        if f.exists():
            last = [json.loads(x) for x in open(f) if x.strip()][-1]
            tr.loc[i, "gpu_hours"] = round(float(last.get("elapsed_h", float("nan"))) * int(r["gpus"]), 2)
    RecordWriter(OUT / "records").write("registry_training_runs", tr, shard="all")
    print(f"gpu_hours filled for {tr.gpu_hours.notna().sum()} / {len(tr)} runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["train", "eval", "hours"], required=True)
    ap.add_argument("--gpus", default=None, help="comma list, default: all visible")
    ap.add_argument("--node_rank", type=int, default=int(os.environ.get("NODE_RANK", 0)))
    ap.add_argument("--num_nodes", type=int, default=int(os.environ.get("NUM_NODES", 1)))
    ap.add_argument("--models", nargs="+", default=None, help="model codes, e.g. C2B W5B")
    ap.add_argument("--benchmarks", nargs="+", default=None)
    ap.add_argument("--id", help="run exactly one training run or evaluation pass by registry id")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "hours":
        return record_gpu_hours()

    import torch
    gpus = [int(g) for g in a.gpus.split(",")] if a.gpus else list(range(torch.cuda.device_count()))
    if a.what == "train":
        jobs = [j for j in train_jobs() if not a.models or j.r["model"] in a.models]
        jobs = sorted(jobs, key=lambda j: j.run_id)
        name, done, ready, per = (lambda j: j.run_id), train_done, train_ready, 4
    else:
        ev = load("registry_evaluations", OUT / "records", required=True)
        if a.models:
            ev = ev[ev.model.isin(a.models)]
        if a.benchmarks:
            ev = ev[ev.benchmark.isin(a.benchmarks)]
        jobs = [r for r in ev.to_dict("records")]
        name, done, ready, per = (lambda r: r["eval_id"]), eval_done, eval_ready, 1
    if a.id:
        jobs = [j for j in jobs if name(j) == a.id]
        if len(jobs) != 1:
            ap.error(f"unknown or ambiguous id: {a.id}")
    jobs = [j for i, j in enumerate(jobs) if i % a.num_nodes == a.node_rank]
    pending = [j for j in jobs if not done(j)]
    print(f"{len(jobs)} {a.what} jobs on this node, {len(pending)} pending, GPUs {gpus}")
    if a.dry:
        for j in pending:
            print(" ", name(j), "(ready)" if ready(j) else "(waiting)")
        return
    if pending and not gpus:
        ap.error("no CUDA devices available")
    if a.id and pending and not ready(pending[0]):
        ap.error(f"missing prerequisite checkpoint or selection for {a.id}")
    if any((int(j.r["gpus"]) if a.what == "train" else 1) > len(gpus) for j in pending):
        ap.error("a scheduled job requires more GPUs than are available")
    failed = []
    free_gpus = list(gpus)
    running = []
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    port = 29500 + 100 * a.node_rank
    while pending or running:
        for proc, grp, j, rest in list(running):
            if proc.poll() is None:
                continue
            running.remove((proc, grp, j, rest))
            if proc.returncode == 0 and rest:
                p = subprocess.Popen(rest[0], env=proc._env, cwd=ROOT, stdout=proc._log, stderr=subprocess.STDOUT)
                p._env, p._log = proc._env, proc._log
                running.append((p, grp, j, rest[1:]))
                continue
            if proc.returncode != 0:
                failed.append(name(j))
                print(f"[fail] {name(j)} (rc={proc.returncode}); see logs")
            free_gpus.extend(grp)
            free_gpus.sort()
        for j in list(pending):
            need = int(j.r.get("gpus", per)) if a.what == "train" else 1
            if len(free_gpus) < need:
                continue
            if not ready(j):
                continue
            grp = [free_gpus.pop(0) for _ in range(need)]
            pending.remove(j)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, grp)), PYTHONPATH=str(ROOT))
            port += 1
            cmds = train_commands(j, grp, port) if a.what == "train" else eval_commands(j)
            log = open(logs / f"{a.what}__{name(j).replace('/', '__')}.log", "a")
            p = subprocess.Popen(cmds[0], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            p._env, p._log = env, log
            running.append((p, grp, j, cmds[1:]))
            print(f"[start] {name(j)} on GPUs {grp}")
        if failed and not running:
            raise SystemExit(f"Failed jobs: {failed}")
        if not running and pending and not any(ready(j) for j in pending):
            print("remaining jobs wait for runs scheduled on another node; sleeping")
        if pending or running:
            time.sleep(20)
    print("all jobs finished")


if __name__ == "__main__":
    main()
