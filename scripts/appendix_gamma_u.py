"""Table S7 - dispersion hidden by shared initial noise (Gamma_u), base models.

For each of the 50 PisaBench frames and 16 replay groups: a reference generation, one with
independent initial noise and one whose initial noise is tied to the reference; every
generation is judged by the PISA mask pipeline (landed by protocol frame 16).  Run at the
training sampler noise and at half of it.

    python scripts/appendix_gamma_u.py --models C2B W5B CV5B C14B
Writes records/shared_noise_replays/<model>_<train|half>.csv
"""
import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.config import CONF, to_dict  # noqa: E402
from sibpo.eval.benchmarks import EvalCtx, eval_gamma_u  # noqa: E402
from sibpo.eval.generate import DeploySetting, load_eval_model  # noqa: E402
from sibpo.records.codes import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["C2B", "W5B", "CV5B", "C14B"])
    ap.add_argument("--groups", type=int, default=16)
    a = ap.parse_args()
    dev = torch.device("cuda")
    for code in a.models:
        cfg = OmegaConf.load(CONF / "models" / f"{MODELS[code]}.yaml")
        m = to_dict(cfg.model)
        ev = to_dict(cfg.get("eval_model", {})) if "eval_model" in cfg else {}
        wm = load_eval_model(m, None, dev, ev.get("height", m["height"]), ev.get("width", m["width"]), 33)
        for label, nm in (("train", 1.0), ("half", 0.5)):
            ctx = EvalCtx(f"gamma_u_{code}_{label}", "s0", DeploySetting("sde", 1.0, None, nm), model_code=code)
            r = eval_gamma_u(wm, ctx, dev, groups=a.groups, noise_label=label)
            print(code, label, r)
        del wm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
