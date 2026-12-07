"""Educational CPU experiment: learn a known three-cell distribution with Eq. (4–5)."""
import argparse

import torch

from sibpo.core.advantages import compute_advantages, preset
from sibpo.core.theory import bregman


def run(seed, method, trace):
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed)
    target = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float64)
    logits = torch.tensor([-0.8, 0.0, 0.8], dtype=torch.float64, requires_grad=True)
    group_size, histories = 5, 160
    cfg = preset("sibpo", scale="none", clip=None)
    optimizer = torch.optim.SGD([logits], lr=0.8)
    start = logits.detach().softmax(0)
    for step in range(160):
        logp = logits.log_softmax(0)
        with torch.no_grad():
            draws = torch.multinomial(logp.exp(), histories * group_size, replacement=True,
                                      generator=rng).reshape(histories, group_size)
            record = torch.multinomial(target, histories, replacement=True, generator=rng)
            kernel = draws[:, :, None] == draws[:, None, :]
            matches = draws == record[:, None]
            if method == "sibpo":
                result = compute_advantages(cfg, K=kernel, k_y=matches)
                rewards, adv = result.rewards, result.advantages
            else:
                rewards = adv = matches.double()
        optimizer.zero_grad()
        loss = -(logp[draws] * adv).mean()
        loss.backward()
        if trace and step in (0, 39, 79, 159):
            print("step", step, "p", logp.detach().exp().tolist(), "siblings", draws[0].tolist(),
                  "reward", rewards[0].tolist(), "advantage", adv[0].tolist(),
                  "gradient norm", logits.grad.norm().item())
        optimizer.step()
    end = logits.detach().softmax(0)
    distance = (target - end).abs().sum().item() / 2
    print("seed", seed, "method", method, "target", target.tolist(), "initial", start.tolist(), "learned", end.tolist())
    print(f"TV={distance:.6f}  D_start={bregman(target, start, 3):.6f}  D_end={bregman(target, end, 3):.6f}")
    if seed == 17 and method == "sibpo" and distance > 0.05:
        raise RuntimeError("Fixed-seed run exceeds the prespecified TV tolerance of 0.05")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Compare both objectives at three fixed seeds")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.compare:
        for seed in (17, 23, 41):
            for method in ("sibpo", "single-match"):
                run(seed, method, trace=True)
    else:
        run(17, "sibpo", trace=False)
