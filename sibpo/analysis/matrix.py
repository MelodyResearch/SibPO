"""The complete experiment matrix of the paper as two registries.

``training_plan()``   555 training runs   (one row per run_id)
``evaluation_plan()`` 1,428 evaluation passes (one row per eval_id)

Both are written by ``scripts/09_build_registry.py`` to ``$SIBPO_OUT/records/`` in the
schema of ``sibpo.records.schema``; ``scripts/11_run_matrix.py`` executes them and every
observation row produced by an evaluation carries its eval_id.  Selected learning rates /
KL weights (stage 10) and spread-matched deployment settings (stage 12) are filled in when
those stages have run; until then the corresponding fields read ``pending``.

Accounting (paper, Appendix B / C):
  * Table 1 trained rows x {full, no_falling, 8 Physion all-but-one} x 3 seeds on Cosmos-2B
  * Table 2 / S6 / S8 members on Cosmos-2B; G = 4, 16 (Table S1, P = 32 / G);
    restart from Flow-GRPO (50 updates) and continuation to 450 updates (Appendix F)
  * Table 1 rows + EBFT on Wan2.2-5B, CogVideoX-5B, Cosmos-14B; shared noise on Wan2.2
  * iVideoGPT: 7 post-training methods on RT-1
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..records.codes import (BENCH_PREFIX, BENCH_SIZE, DEPLOYMENTS, METHODS, PHYSION_SCENARIOS, SEEDS, hparam_source,
                             run_id)

PUBLISHED = ("sft", "rlvr", "fgrpo", "oro_seg", "oro_flow", "oro_depth", "dynboost", "divgrpo", "dphrl")
TABLE1_TRAINED = PUBLISHED + ("sibpo_m0", "sibpo")
TABLE2_EXTRA = ("ebft", "success", "single_cmp", "sibpo_lam05", "sibpo_lam15")       # group mean = mean-of-others run
TABLE_S6 = ("sibpo_meanothers", "sibpo_stdnorm", "sibpo_sharednoise", "sibpo_otherhist")
TABLE_S8 = ("fgrpo_judge015", "fgrpo_judge030", "sibpo_judge015", "sibpo_judge030")
GROUP_SIZE_METHODS = ("fgrpo", "success", "sibpo_m0", "sibpo", "sibpo_meanothers", "sibpo_stdnorm")
RESTART_METHODS = ("fgrpo", "success", "sibpo_m0", "sibpo")
IVG_METHODS = ("sft", "rlvr_retrained", "dynboost", "divgrpo", "dphrl", "sibpo_l1lpips", "sibpo")
OTHER_MODELS = ("W5B", "CV5B", "C14B")
OSP_RELEASED = ("psft", "oro_seg", "oro_flow", "oro_depth")
APPF_CKPTS = (25, 50, 75, 100)                 # intermediate checkpoints of the main runs
CONTINUE_CKPTS = (200, 300, 450)               # continuation runs (150 -> 450 updates)
RESTART_CKPTS = (160, 175, 200)                # restart runs (+10, +25, +50 updates)

OUT = Path(os.environ.get("SIBPO_OUT", "outputs"))
PENDING = "pending"


# ---------------------------------------------------------------------------------------------- selections
IVG_HPARAMS = (0.01, 1e-5)      # token model: fixed KL weight / lr (scripts/rlvr_world/common.sh), no sweep


def selected_hparams(model: str, method: str) -> tuple:
    """(kl_weight, learning_rate) chosen by scripts/10_select_hparams.py, or pending."""
    if model == "IVG":
        return IVG_HPARAMS
    p = OUT / "selection" / f"video__{hparam_source(method)}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return float(d["kl_beta"]), float(d["lr"])
    return PENDING, PENDING


def spread_matched(method_code: str) -> dict | None:
    p = OUT / "selection" / "spread_match.json"
    if p.exists():
        d = json.loads(p.read_text())
        key = "base" if method_code == "base_sm" else "fgrpo"
        if key in d:
            return d[key]
    return None


# ---------------------------------------------------------------------------------------------- training
def _train_row(model, method, regime, G, updates, seed, init="base", note=""):
    kl, lr = selected_hparams(model, method)
    return dict(run_id=run_id(model, method, regime, G, updates, seed), model=model, method=method, data_regime=regime,
                group_size=G, histories_per_update=32 // G, updates=updates, seed=seed, init_from=init, lora_rank=64,
                kl_weight=kl, learning_rate=lr, gpus=min(4, 32 // G), gpu_type="A100-80GB", precision="bf16", gpu_hours=float("nan"),
                note=note)


def training_plan() -> list[dict]:
    rows = []
    for s in SEEDS:
        for m in TABLE1_TRAINED + TABLE2_EXTRA + TABLE_S6 + TABLE_S8:
            rows.append(_train_row("C2B", m, "full", 8, 150, s))
        for m in TABLE1_TRAINED:
            rows.append(_train_row("C2B", m, "no_falling", 8, 150, s, note="PisaBench held-out (no falling histories)"))
            for sc in PHYSION_SCENARIOS:
                rows.append(_train_row("C2B", m, f"no_physion_{sc}", 8, 150, s, note="Physion all-but-one"))
        for G in (4, 16):
            for m in GROUP_SIZE_METHODS:
                rows.append(_train_row("C2B", m, "full", G, 150, s, note="Table S1 / S6 group size, P = 32 / G"))
        src = run_id("C2B", "fgrpo", "full", 8, 150, s)
        for m in RESTART_METHODS:
            rows.append(_train_row("C2B", m, "restart", 8, 50, s, init=src, note="Table S1 restart from Flow-GRPO, 50 updates"))
        for m in ("fgrpo", "sibpo"):
            rows.append(_train_row("C2B", m, "continue", 8, 300, s, init=run_id("C2B", m, "full", 8, 150, s),
                                   note="Appendix F continuation, updates 150 -> 450"))
        for model in OTHER_MODELS:
            for m in TABLE1_TRAINED + ("ebft",) + (("sibpo_sharednoise",) if model == "W5B" else ()):
                rows.append(_train_row(model, m, "full", 8, 150, s))
        for m in IVG_METHODS:
            rows.append(_train_row("IVG", m, "rt1", 8, 150, s, note="iVideoGPT via RLVR-World (scripts/rlvr_world)"))
    return rows


# ---------------------------------------------------------------------------------------------- evaluation
class _Evals:
    def __init__(self):
        self.rows, self.count = [], {}

    def add(self, bench, model, method, regime="full", G=8, deploy="w0", ckpt=150, seeds=SEEDS, heldout=None,
            train_regime=None, train_updates=None):
        for s in seeds:
            pre = BENCH_PREFIX[bench]
            self.count[pre] = self.count.get(pre, 0) + 1
            meta = METHODS[method]
            if method in ("base", "base_sm"):
                trid = "none (no post-training)"
            elif method in ("rlvr_released",) or model == "OSP":
                trid = "released checkpoint"
            else:
                trained = meta.trains_as or method
                tr_reg = train_regime or regime
                trid = run_id(model, trained, tr_reg, G, train_updates or (50 if tr_reg == "restart" else
                                                                            300 if tr_reg == "continue" else 150), s)
            dep = DEPLOYMENTS[deploy]
            if "selected_by" in dep:
                sm = spread_matched(method)
                guidance = f"{sm['guidance_mult']:g}w0" if sm else PENDING
                noise = sm["noise_mult"] if sm else PENDING
                sampler = "stochastic"
            else:
                guidance, noise = dep["guidance"], dep["noise_mult"]
                sampler = "ODE" if dep["sampler"] == "ode" else "stochastic"
            n_units, n_gen = BENCH_SIZE[bench]
            if heldout:
                n_units = "150"
            self.rows.append(dict(
                eval_id=f"{pre}{self.count[pre]:04d}", benchmark=bench, model=model, method=method, data_regime=regime,
                group_size="-" if model == "OSP" else f"G{G}", deployment=deploy, checkpoint_update=ckpt, seed=s,
                n_units=n_units, n_gen_per_unit=n_gen, heldout_scenario=heldout, guidance=guidance, sampler=sampler,
                sampler_noise_multiplier=noise, training_run_id=trid, source=None))


def evaluation_plan() -> list[dict]:
    E = _Evals()
    PB, PH, KU, PW = "PisaBench-distribution", "Physion-OCP", "Kubric-distributional", "PAWBench+CaliBench"
    SV, SVR, IV = "single-video (PisaBench real, Physics-IQ, VBench-I2V)", "single-video (PisaBench real)", "iVideoGPT RT-1 + Real2Sim"

    # --- trained-mechanism benchmarks shared by Table 1 / S2 / S4 / S5 (KU, PW, SV) and PB / PH main cells
    for bench in (PB, PH, KU, PW, SV):
        for model in ("C2B",) + OTHER_MODELS:
            E.add(bench, model, "base")
            extra = ("ebft",) if (model != "C2B" or bench in (PB, PH)) else ()
            for m in TABLE1_TRAINED + extra:
                E.add(bench, model, m)
            if model == "C2B":
                E.add(bench, "C2B", "base_sm", deploy="sm_base")
                E.add(bench, "C2B", "fgrpo_sm", deploy="sm_fgrpo")
    # --- PisaBench: deployments, held-out, Table 2 / S1 / S6 / S8, Appendix F, released PISA
    for d in ("ode", "w1", "w1.5"):
        for m in ("base", "fgrpo", "sibpo"):
            E.add(PB, "C2B", m, deploy=d)
    for model in ("W5B", "CV5B"):
        for d in ("w1", "w1.5"):
            E.add(PB, model, "base", deploy=d)
    E.add(PB, "W5B", "sibpo_sharednoise")
    for m in TABLE1_TRAINED:
        E.add(PB, "C2B", m, regime="no_falling")
    E.add(PB, "C2B", "fgrpo_sm", regime="no_falling", deploy="sm_fgrpo")
    for G in (4, 16):
        for m in GROUP_SIZE_METHODS:
            E.add(PB, "C2B", m, G=G)
    for m in TABLE2_EXTRA[1:] + TABLE_S6 + TABLE_S8:
        E.add(PB, "C2B", m)
    for m in ("fgrpo", "sibpo"):
        for u in APPF_CKPTS:
            E.add(PB, "C2B", m, ckpt=u)
        for u in CONTINUE_CKPTS:
            E.add(PB, "C2B", m, ckpt=u, train_regime="continue")
    E.add(PB, "C2B", "sibpo_otherhist", ckpt=50)
    for m in RESTART_METHODS:
        for u in RESTART_CKPTS:
            E.add(PB, "C2B", m, regime="restart", ckpt=u)
    for m in OSP_RELEASED:
        E.add(PB, "OSP", m, regime="released", ckpt=0, seeds=("-",))
    # --- Physion: deployments, Table 2 / S6 / S8, all-but-one held-out
    for d in ("ode", "w1", "w1.5"):
        for m in ("base", "fgrpo", "sibpo"):
            E.add(PH, "C2B", m, deploy=d)
    for m in TABLE2_EXTRA[1:] + TABLE_S6 + TABLE_S8:
        E.add(PH, "C2B", m)
    for G in (4, 16):
        for m in ("sibpo_meanothers", "sibpo_stdnorm"):
            E.add(PH, "C2B", m, G=G)
    for m in TABLE1_TRAINED:
        for sc in PHYSION_SCENARIOS:
            E.add(PH, "C2B", m, regime=f"no_physion_{sc}", heldout=sc)
    for sc in PHYSION_SCENARIOS:
        E.add(PH, "C2B", "fgrpo_sm", regime=f"no_physion_{sc}", deploy="sm_fgrpo", heldout=sc)
    # --- released PISA checkpoints: single-video metrics only
    for m in OSP_RELEASED:
        E.add(SVR, "OSP", m, regime="released", ckpt=0, seeds=("-",))
    # --- iVideoGPT
    E.add(IV, "IVG", "base", regime="rt1")
    for m in IVG_METHODS:
        E.add(IV, "IVG", m, regime="rt1")
    E.add(IV, "IVG", "rlvr_released", regime="released", ckpt=0, seeds=("-",))
    return E.rows


# ---------------------------------------------------------------------------------------------- execution view
@dataclass(frozen=True)
class TrainJob:
    row: tuple  # frozen items of a training_plan row

    @property
    def r(self) -> dict:
        return dict(self.row)

    @property
    def run_id(self) -> str:
        return self.r["run_id"]

    @property
    def depends_on(self) -> str | None:
        init = self.r["init_from"]
        return None if init == "base" else init

    def cli(self) -> list[str]:
        from ..records.codes import MODELS, data_config
        r = self.r
        if r["model"] == "IVG":
            return ["bash", "scripts/rlvr_world/train.sh", r["method"], r["seed"][1:], r["run_id"]]
        meth = METHODS[r["method"]]
        ov = [f"run.name={r['run_id']}", f"train.seed={r['seed'][1:]}", f"train.G={r['group_size']}",
              f"train.P={r['histories_per_update']}", f"train.num_updates={r['updates']}", *meth.overrides]
        if r["kl_weight"] != PENDING:
            ov += [f"train.kl_beta={r['kl_weight']}", f"train.lr={r['learning_rate']}"]
        if r["init_from"] != "base":
            ov += [f"model.init_lora=${{oc.env:SIBPO_OUT,outputs}}/runs/{r['init_from']}/final.pt",
                   "train.save_every=5" if r["data_regime"] == "restart" else "train.save_every=25"]
        return ["-m", "sibpo.train.launch", "--model", MODELS[r["model"]], "--method", meth.config,
                "--data", data_config(r["data_regime"]), *ov]


def train_jobs() -> list[TrainJob]:
    return [TrainJob(tuple(r.items())) for r in training_plan()]


def checkpoint_for(eval_row: dict) -> str | None:
    """LoRA file of an evaluation pass, relative to the run directory (None = base / released)."""
    trid = eval_row["training_run_id"]
    if not isinstance(trid, str) or "/" not in trid:
        return None
    regime = trid.split("/")[2]
    total = int(eval_row["checkpoint_update"])
    own = total - 150 if regime in ("restart", "continue") else total
    updates = int(trid.split("/")[4][1:])
    return "final.pt" if own == updates else f"ckpt/update_{own:04d}.pt"
