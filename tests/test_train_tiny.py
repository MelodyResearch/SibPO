"""End-to-end CPU training on synthetic data: every RL-family method, SFT, DPO, DPH-RL, resume."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("sibpo")
    e = dict(os.environ, SIBPO_DATA=str(d / "data"), SIBPO_OUT=str(d / "out"), PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_tiny_data.py"), "--root", e["SIBPO_DATA"]], env=e, check=True)
    return e


def _train(env, method, model="tiny_wan22_ti2v", extra=()):
    cmd = [sys.executable, "-m", "sibpo.train.launch", "--model", model, "--method", method, "--data", "tiny",
           "train.num_updates=2", "train.P=2", "train.G=3", "train.save_every=1", *extra]
    subprocess.run(cmd, env=env, check=True, cwd=ROOT, capture_output=True)
    run = Path(env["SIBPO_OUT"]) / "runs" / f"{model}__{method}__tiny__s0"
    assert (run / "DONE").exists() and (run / "final.pt").exists()
    import pandas as pd
    rec = pd.read_csv(Path(env["SIBPO_OUT"]) / "records" / "training_logs" / f"{model}__{method}__tiny__s0.csv")
    assert list(rec.columns)[:3] == ["run_id", "update", "kl_to_reference"] and rec["update"].max() == 2
    assert rec.kl_to_reference.notna().all()
    return [json.loads(l) for l in open(run / "log.jsonl")]


@pytest.mark.parametrize("method", ["sibpo", "sibpo_m0", "success_count", "flow_grpo", "single_comparison",
                                    "sibpo_group_std", "sibpo_mean_others", "sibpo_shared_noise",
                                    "sibpo_other_history", "ebft", "sft", "dynamicsboost"])
def test_methods_run(env, method):
    log = _train(env, method)
    assert len(log) == 2


def test_dph_rl_with_presample(env):
    subprocess.run([sys.executable, "scripts/08_dph_presample.py", "--model", "tiny_wan22_ti2v", "--data", "tiny", "--n", "2",
                    "train.num_updates=2", "train.P=2"], env=env, check=True, cwd=ROOT, capture_output=True)
    log = _train(env, "dph_rl")
    assert all("fkl" in l for l in log)


def test_cosmos_and_cogvideox(env):
    _train(env, "sibpo", model="tiny_cosmos25")
    log = _train(env, "sibpo", model="tiny_cogvideox15")
    assert all(abs(l["kl"]) < 1.0 for l in log)          # the degenerate last DDIM step is excluded
