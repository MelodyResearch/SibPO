"""Check the expected score gradient against an independent finite difference of Eq. (3)."""
import itertools

import numpy as np
import pytest
import torch

from sibpo.core.advantages import compute_advantages, preset
from sibpo.core.sibling_reward import sibling_paired_reward
from sibpo.core.theory import bregman


@pytest.mark.parametrize("logit", [-2.0, 0.0, 2.0])
def test_expected_gradient(logit):
    theta = torch.tensor(logit, dtype=torch.float64, requires_grad=True)
    p = theta.sigmoid()
    q, group = 0.65, 4
    draws = torch.tensor(list(itertools.product([0, 1], repeat=group)))
    logp = torch.where(draws.bool(), p.log(), (1 - p).log())
    weights = logp.detach().sum(dim=1).exp()
    kernel = draws[:, :, None] == draws[:, None, :]
    score = 0
    for y, prob in [(1, q), (0, 1 - q)]:
        adv = compute_advantages(preset("sibpo", scale="none", clip=None), K=kernel, k_y=draws == y)
        score += prob * (weights * (adv.advantages * logp).mean(dim=1)).sum()
    gradient, = torch.autograd.grad(score, theta)

    def objective(value):
        freq = 1 / (1 + np.exp(-value))
        return -bregman([1 - q, q], [1 - freq, freq], group - 2)

    step = 1e-5
    expected = (objective(logit + step) - objective(logit - step)) / (2 * step)
    assert gradient.item() == pytest.approx(expected, abs=2e-8)


def test_insufficient_independent_partners():
    with pytest.raises(ValueError):
        sibling_paired_reward(torch.eye(3), torch.ones(3), M=2, lam=1)
