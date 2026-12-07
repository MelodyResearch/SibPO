"""Short codes used in run ids, eval ids and every record table.

run_id  = <model>/<method>/<data regime>/G<G>/u<updates>/s<seed>     e.g. C2B/sibpo/full/G8/u150/s0
eval_id = <benchmark prefix><4 digits>                               e.g. PB0139
"""
from __future__ import annotations

from dataclasses import dataclass, field

MODELS = {  # code -> repo model config (configs/models/<key>.yaml); IVG / OSP run through their own stacks
    "C2B": "cosmos25_2b", "W5B": "wan22_ti2v_5b", "CV5B": "cogvideox15_5b_i2v", "C14B": "cosmos25_14b",
    "IVG": "ivideogpt", "OSP": "pisa_released",
}
MODEL_CODE = {v: k for k, v in MODELS.items()}
VIDEO_MODELS = ("C2B", "W5B", "CV5B", "C14B")
PHYSION_SCENARIOS = ("dominoes", "support", "collide", "contain", "drop", "link", "roll", "drape")
SEEDS = ("s0", "s1", "s2")


@dataclass(frozen=True)
class Method:
    code: str
    config: str | None                 # configs/methods/<config>.yaml (None: evaluation-only alias)
    overrides: tuple = ()
    hparams_from: str | None = None    # method code whose selected lr / KL weight it shares
    trains_as: str | None = None       # evaluation-only alias -> code of the trained run it evaluates
    label: str = ""


METHODS = {m.code: m for m in [
    Method("sft", "sft", label="SFT"),
    Method("rlvr", "rlvr_world", label="RLVR-World"),
    Method("fgrpo", "flow_grpo", label="Flow-GRPO"),
    Method("oro_seg", "oro_seg", label="ORO (Seg)"),
    Method("oro_flow", "oro_flow", label="ORO (Flow)"),
    Method("oro_depth", "oro_depth", label="ORO (Depth)"),
    Method("dynboost", "dynamicsboost", label="DynamicsBoost"),
    Method("divgrpo", "diverse_grpo", label="DiverseGRPO"),
    Method("dphrl", "dph_rl", label="DPH-RL"),
    Method("ebft", "ebft", label="EBFT"),
    Method("sibpo", "sibpo", label="SibPO (ours)"),
    Method("sibpo_m0", "sibpo_m0", hparams_from="sibpo", label="SibPO, M = 0"),
    Method("success", "success_count", label="Success count"),
    Method("single_cmp", "single_comparison", label="Single comparison"),
    Method("sibpo_lam05", "sibpo_lam0.5", hparams_from="sibpo", label="SibPO, lambda = 0.5"),
    Method("sibpo_lam15", "sibpo_lam1.5", hparams_from="sibpo", label="SibPO, lambda = 1.5"),
    Method("sibpo_meanothers", "sibpo_mean_others", hparams_from="sibpo", label="Mean-of-others baseline"),
    Method("sibpo_stdnorm", "sibpo_group_std", hparams_from="sibpo", label="Group std normalisation"),
    Method("sibpo_sharednoise", "sibpo_shared_noise", hparams_from="sibpo", label="Shared initial noise"),
    Method("sibpo_otherhist", "sibpo_other_history", hparams_from="sibpo", label="Partner from another history"),
    Method("fgrpo_judge015", "flow_grpo", ("method.judge_flip=0.15",), hparams_from="fgrpo", label="Flow-GRPO, eta = 0.15"),
    Method("fgrpo_judge030", "flow_grpo", ("method.judge_flip=0.30",), hparams_from="fgrpo", label="Flow-GRPO, eta = 0.30"),
    Method("sibpo_judge015", "sibpo", ("method.judge_flip=0.15",), hparams_from="sibpo", label="SibPO, eta = 0.15"),
    Method("sibpo_judge030", "sibpo", ("method.judge_flip=0.30",), hparams_from="sibpo", label="SibPO, eta = 0.30"),
    # iVideoGPT (scripts/rlvr_world/train.sh <code>)
    Method("rlvr_retrained", "rlvr_world", label="RLVR-World (retrained)"),
    Method("sibpo_l1lpips", "sibpo", hparams_from="sibpo", label="SibPO, L1+LPIPS kernel"),
    # evaluation-only aliases
    Method("base", None, label="Base model"),
    Method("base_sm", None, label="Base model†"),
    Method("fgrpo_sm", None, trains_as="fgrpo", label="Flow-GRPO†"),
    Method("rlvr_released", None, label="RLVR-World (released)"),
    Method("psft", None, label="PSFT (released)"),
]}

# hyper-parameter selection happens once per method on the validation split (Cosmos-2B for
# the video models, iVideoGPT for the token model); every other method shares a selection
SELECTED_METHODS = ("sft", "rlvr", "fgrpo", "oro_seg", "oro_flow", "oro_depth", "dynboost", "divgrpo", "dphrl", "ebft",
                    "sibpo", "success", "single_cmp")


def hparam_source(method_code: str) -> str:
    m = METHODS[method_code]
    return m.hparams_from or method_code


# deployment settings (Table S9 / Appendix C).  sm_* are chosen by scripts/12_spread_match.py
DEPLOYMENTS = {
    "w0": dict(sampler="sde", guidance_mult=1.0, guidance_abs=None, noise_mult=1.0, guidance="1.0w0"),
    "ode": dict(sampler="ode", guidance_mult=1.0, guidance_abs=None, noise_mult=0.0, guidance="1.0w0"),
    "w1": dict(sampler="sde", guidance_mult=1.0, guidance_abs=1.0, noise_mult=1.0, guidance="w=1"),
    "w1.5": dict(sampler="sde", guidance_mult=1.5, guidance_abs=None, noise_mult=1.0, guidance="1.5w0"),
    "sm_base": dict(sampler="sde", selected_by="spread_match", method="base"),
    "sm_fgrpo": dict(sampler="sde", selected_by="spread_match", method="fgrpo"),
}

# data regimes -> configs/data/<name>.yaml
def data_config(regime: str) -> str:
    if regime in ("full", "restart", "continue"):
        return "mixture_full"
    if regime == "no_falling":
        return "mixture_no_falling"
    if regime.startswith("no_physion_"):
        return "physion_abo_" + regime[len("no_physion_"):]
    raise KeyError(regime)


BENCH_PREFIX = {
    "PisaBench-distribution": "PB", "Physion-OCP": "PH", "Kubric-distributional": "KU", "PAWBench+CaliBench": "PW",
    "single-video (PisaBench real, Physics-IQ, VBench-I2V)": "SV", "single-video (PisaBench real)": "SV",
    "iVideoGPT RT-1 + Real2Sim": "IV",
}
# registry benchmark -> sibpo.eval.benchmarks functions run by one evaluation pass
BENCH_FUNCS = {
    "PisaBench-distribution": ("pisabench_dist",),
    "Physion-OCP": ("physion",),
    "Kubric-distributional": ("kubric",),
    "PAWBench+CaliBench": ("pawbench", "calibench"),
    "single-video (PisaBench real, Physics-IQ, VBench-I2V)": ("pisabench_real", "physics_iq", "vbench_i2v"),
    "single-video (PisaBench real)": ("pisabench_real",),
    "iVideoGPT RT-1 + Real2Sim": ("rt1", "real2sim"),
}
BENCH_SIZE = {
    "PisaBench-distribution": ("50", "128"), "Physion-OCP": ("1200", "8"), "Kubric-distributional": ("150", "64"),
    "PAWBench+CaliBench": ("59", "50/50/32"), "single-video (PisaBench real, Physics-IQ, VBench-I2V)": ("361/198x4/1118", "1"),
    "single-video (PisaBench real)": ("361", "1"), "iVideoGPT RT-1 + Real2Sim": ("256 histories / 50 pairs", "100 / 20"),
}


def run_id(model, method, regime, G, updates, seed) -> str:
    return f"{model}/{method}/{regime}/G{G}/u{updates}/{seed}"


def parse_run_id(rid: str) -> dict:
    model, method, regime, G, u, seed = rid.split("/")
    return dict(model=model, method=method, data_regime=regime, group_size=int(G[1:]), updates=int(u[1:]), seed=seed)
