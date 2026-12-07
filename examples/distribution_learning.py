"""Educational CPU experiment: learn a known three-cell distribution with Eq. (4–5)."""
import torch

from sibpo.core.advantages import compute_advantages, preset
from sibpo.core.theory import bregman


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(17)
    target = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float64)
    logits = torch.tensor([-0.8, 0.0, 0.8], dtype=torch.float64, requires_grad=True)
    group_size, histories = 5, 160
    cfg = preset("sibpo", scale="none", clip=None)
    optimizer = torch.optim.SGD([logits], lr=0.8)
    start = logits.detach().softmax(0)
    for _ in range(160):
        logp = logits.log_softmax(0)
        with torch.no_grad():
            draws = torch.multinomial(logp.exp(), histories * group_size, replacement=True,
                                      generator=rng).reshape(histories, group_size)
            record = torch.multinomial(target, histories, replacement=True, generator=rng)
            kernel = draws[:, :, None] == draws[:, None, :]
            adv = compute_advantages(cfg, K=kernel, k_y=draws == record[:, None]).advantages
        optimizer.zero_grad()
        loss = -(logp[draws] * adv).mean()
        loss.backward()
        optimizer.step()
    end = logits.detach().softmax(0)
    distance = (target - end).abs().sum().item() / 2
    print("target", target.tolist(), "initial", start.tolist(), "learned", end.tolist())
    print(f"TV={distance:.6f}  D_start={bregman(target, start, 3):.6f}  D_end={bregman(target, end, 3):.6f}")
    if distance > 0.05:
        raise RuntimeError("Fixed-seed run exceeds the prespecified TV tolerance of 0.05")


if __name__ == "__main__":
    main()
