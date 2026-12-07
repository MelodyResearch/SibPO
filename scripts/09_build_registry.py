"""Stage 09 - write the experiment plan as record tables.

    python scripts/09_build_registry.py            # -> $SIBPO_OUT/records/registry_{training_runs,evaluations}/all.csv

555 training runs and 1,428 evaluation passes (see sibpo/analysis/matrix.py).  Re-run after
stage 10 (hyper-parameter selection) and stage 12 (spread-matched deployment) to fill the
selected values; eval ids are stable across re-runs.  ``--check DIR`` compares the plan
with another registry (e.g. a released record package) by key.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.analysis.matrix import evaluation_plan, training_plan  # noqa: E402
from sibpo.records.io import RecordWriter, load  # noqa: E402

KEY = ["benchmark", "model", "method", "data_regime", "group_size", "deployment", "checkpoint_update", "seed",
       "heldout_scenario", "training_run_id"]


def compare(ours: pd.DataFrame, other: pd.DataFrame, key) -> dict:
    a = set(ours[key].fillna("nan").astype(str).apply(tuple, axis=1))
    b = set(other[key].fillna("nan").astype(str).apply(tuple, axis=1))
    return dict(ours=len(a), other=len(b), only_ours=sorted(a - b)[:10], only_other=sorted(b - a)[:10], equal=a == b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("SIBPO_OUT", "outputs"), "records"))
    ap.add_argument("--check", default=None, help="records root of another registry to compare with")
    a = ap.parse_args()
    tr, ev = pd.DataFrame(training_plan()), pd.DataFrame(evaluation_plan())
    w = RecordWriter(a.out)
    w.write("registry_training_runs", tr, shard="all")
    w.write("registry_evaluations", ev, shard="all")
    print(f"{len(tr)} training runs, {len(ev)} evaluation passes -> {a.out}")
    print(ev.groupby("benchmark").size().to_string())
    pend = (tr.kl_weight.astype(str) == "pending").sum()
    if pend:
        print(f"{pend} runs still wait for stage 10 (hyper-parameter selection)")
    if a.check:
        rt, re_ = load("registry_training_runs", a.check), load("registry_evaluations", a.check)
        c1 = compare(tr, rt, ["run_id"])
        c2 = compare(ev, re_, KEY)
        print("training runs equal:", c1["equal"], c1 if not c1["equal"] else "")
        print("evaluation passes equal (by key):", c2["equal"], c2 if not c2["equal"] else "")


if __name__ == "__main__":
    main()
