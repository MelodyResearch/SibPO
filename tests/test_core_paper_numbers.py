"""Every number the paper derives analytically, reproduced from the training code.

Run:  pytest -q tests/test_core_paper_numbers.py
"""
import math

import numpy as np
import pytest
import torch

from sibpo.core import theory as T
from sibpo.core.advantages import RunningScale, compute_advantages, preset
from sibpo.core.esp import esp, truncated_inverse_frequency
from sibpo.core.sibling_reward import loo_sibling_baseline, sibling_paired_reward


def _group(outcomes, record):
    a = torch.tensor(outcomes)
    K = (a[:, None] == a[None, :]).double()
    k_y = (a == record).double()
    return K, k_y


# --------------------------------------------------------------------------- Eq. 2
def test_esp_matches_bruteforce():
    import itertools

    vals = torch.rand(7, dtype=torch.float64)
    e = esp(vals, 7)
    for m in range(8):
        brute = sum(math.prod(c) for c in itertools.combinations(vals.tolist(), m)) if m else 1.0
        assert abs(float(e[m]) - brute) < 1e-12


def test_truncated_weight_limits():
    assert float(truncated_inverse_frequency(0.3, 0)) == pytest.approx(1.0)
    assert float(truncated_inverse_frequency(0.0, 6)) == pytest.approx(7.0)   # M + 1
    assert float(truncated_inverse_frequency(0.25, 200)) == pytest.approx(4.0)  # -> 1/p


# --------------------------------------------------------------------------- Section 4.1 / Fig. 2-3
def test_worked_example_contact_record():
    K, k_y = _group([1, 1, 0, 1, 1, 1, 0, 1], 1)
    out = sibling_paired_reward(K, k_y)  # M = G - 2, lam = 1
    contact, nocontact = 0, 2
    assert float(out.omega[contact]) == pytest.approx(1 + 2 / 7 + 1 / 21)  # 1.33
    assert float(out.rho[contact]) == pytest.approx(1.0)
    assert float(out.reward[contact]) == pytest.approx(1 / 3)               # +0.33
    assert float(out.omega[nocontact]) == pytest.approx(4.0)
    assert float(out.reward[nocontact]) == pytest.approx(-1.0)
    b = loo_sibling_baseline(K, k_y)
    assert float(b[contact]) == pytest.approx(0.0, abs=1e-12)
    assert round(float(b[nocontact]), 2) == 0.14
    A = out.reward - b
    assert round(float(A[contact]), 2) == 0.33 and round(float(A[nocontact]), 2) == -1.14


def test_worked_example_nocontact_record_and_average():
    K, k_y = _group([1, 1, 0, 1, 1, 1, 0, 1], 0)
    out = sibling_paired_reward(K, k_y)
    assert float(out.reward[2]) == pytest.approx(3.0)
    assert float(out.reward[0]) == pytest.approx(-1.0)
    # averaged over records with contact probability 0.6 (Section 4.1)
    K1, ky1 = _group([1, 1, 0, 1, 1, 1, 0, 1], 1)
    r1 = sibling_paired_reward(K1, ky1).reward
    assert 0.6 * float(r1[2]) + 0.4 * float(out.reward[2]) == pytest.approx(0.6)
    assert 0.6 * float(r1[0]) + 0.4 * float(out.reward[0]) == pytest.approx(-0.2)


def test_figure3_estimators():
    cfgs = {"flow": preset("single_comparison", clip=None),
            "grpo_sib": preset("grpo_plus_sibling", clip=None),
            "sibpo": preset("sibpo", scale="none", clip=None)}
    K, k_y = _group([1, 1, 0, 1, 1, 1, 0, 1], 1)
    res = {n: compute_advantages(c, K=K[None], k_y=k_y[None]).advantages[0] for n, c in cfgs.items()}
    assert [round(float(x), 2) for x in res["flow"][[0, 2]]] == [0.58, -1.73]
    assert torch.allclose(res["flow"], res["grpo_sib"], atol=1e-4)  # Prop. 2 part 3
    assert [round(float(x), 2) for x in res["sibpo"][[0, 2]]] == [0.33, -1.14]
    # PisaBench group of Fig. 3b: record is the minority outcome
    K, k_y = _group([1, 1, 0, 1, 1, 1, 0, 1], 0)
    flow = compute_advantages(cfgs["flow"], K=K[None], k_y=k_y[None]).advantages[0]
    sib = compute_advantages(cfgs["sibpo"], K=K[None], k_y=k_y[None]).advantages[0]
    assert [round(float(x), 2) for x in flow[[0, 2]]] == [-0.58, 1.73]
    assert [round(float(x), 2) for x in sib[[0, 2]]] == [-1.0, 3.0]


def test_prop2_part3_std_norm_erases_sibling_term():
    """Binary outcome, M <= G-2, lam <= 1: group mean + std == single comparison."""
    G = 8
    for n1 in range(1, G):
        for y in (0, 1):
            K, k_y = _group([1] * n1 + [0] * (G - n1), y)
            for lam in (0.5, 1.0):
                for M in (0, 3, G - 2):
                    a = compute_advantages(preset("sibpo_group_std", M=M, lam=lam, clip=None, std_eps=1e-12), K=K[None], k_y=k_y[None])
                    b = compute_advantages(preset("single_comparison", clip=None, std_eps=1e-12), K=K[None], k_y=k_y[None])
                    assert torch.allclose(a.advantages, b.advantages, atol=1e-5)


# --------------------------------------------------------------------------- Lemma S1
def test_lemma_s1_unbiased_monte_carlo():
    torch.manual_seed(0)
    G, M, n_cells = 6, 4, 3
    probs = torch.tensor([0.6, 0.3, 0.1])
    n = 40000
    a = torch.multinomial(probs, n * G, replacement=True).view(n, G)
    a[:, 0] = 2  # condition on a_g = rare cell
    K = (a[:, :, None] == a[:, None, :]).double()
    out = sibling_paired_reward(K, torch.zeros(n, G, dtype=torch.float64), M=M, lam=1.0)
    p = 0.1
    assert float(out.omega[:, 0].mean()) == pytest.approx(float(truncated_inverse_frequency(p, M)), rel=0.02)
    assert float(out.rho[:, 0].mean()) == pytest.approx(p * float(truncated_inverse_frequency(p, M)), rel=0.03)


# --------------------------------------------------------------------------- Table 2 theory columns
@pytest.mark.parametrize(
    "M,lam,p_star,rest",
    [(0, 0.0, 1.000, -0.50), (7, 0.0, 0.658, 2.79), (0, 1.0, 0.650, 1.00),
     (6, 0.5, 0.656, 2.96), (6, 1.5, 0.645, 4.12), (6, 1.0, 0.650, 3.54)],
)
def test_table2_theory(M, lam, p_star, rest):
    q = 0.65
    assert round(T.stationary_binary(q, M, lam), 3) == p_star
    assert round(T.restoring_update(q, M, lam), 2) == rest


def test_table2_group_mean_row_by_enumeration():
    q, G = 0.65, 8
    ref = T.enumerate_binary_update(0.95, q, G, preset("sibpo_m0"))
    assert ref == pytest.approx(-0.6, abs=1e-6)
    # the LOO estimator reproduces the closed form exactly (Prop. 2 part 1)
    assert T.enumerate_binary_update(0.95, q, G, preset("sibpo")) / ref == pytest.approx(3.5429, abs=1e-3)
    # 'group mean' row: mean-of-others baseline (GRPO's mean differs by (G-1)/G only)
    u = T.enumerate_binary_update(0.95, q, G, preset("sibpo_mean_others"))
    assert round(u / ref, 2) == 3.52
    assert round(T.stationary_binary_enumerated(q, G, preset("sibpo_mean_others")), 3) == 0.651
    v = T.enumerate_binary_update(0.95, q, G, preset("sibpo_group_mean"))
    assert v == pytest.approx(u * (G - 1) / G, rel=1e-6)


def test_prop2_part2_lambda_eff_for_m0():
    q, G = 0.65, 8
    lam_eff = (G - 2) / (G - 1)
    p = T.stationary_binary_enumerated(q, G, preset("sibpo_m0", baseline="mean_others"))
    assert p == pytest.approx(T.stationary_binary_m0(q, lam_eff), abs=1e-6)


# --------------------------------------------------------------------------- Appendix A numbers
def test_success_count_binary_group_sizes():
    assert [round(T.stationary_binary(0.65, G - 1, 0.0), 3) for G in (4, 8, 16)] == [0.713, 0.658, 0.650]


def test_success_count_landing_distribution():
    q = [0.05, 0.15, 0.30, 0.25, 0.15, 0.10]
    expect = {4: ([0, 0.052, 0.509, 0.387, 0.052, 0], 0.198),
              8: ([0, 0.139, 0.390, 0.316, 0.139, 0.017], 0.094),
              16: ([0, 0.155, 0.332, 0.275, 0.155, 0.083], 0.050)}
    for G, (p_ref, ks) in expect.items():
        p = T.success_count_maximizer(q, G - 1)
        assert np.allclose(p.round(3), p_ref, atol=1e-3)
        assert round(T.ks_discrete(p, q), 3) == ks
    mode = np.eye(6)[2]
    assert T.ks_discrete(mode, q) == pytest.approx(0.5)


def test_shared_noise_stationary_points():
    assert [round(T.shared_noise_stationary(0.65, a, 0), 3) for a in (1, 2, 4)] == [0.699, 0.778, 0.905]
    assert [round(T.shared_noise_stationary(0.65, a, 6), 3) for a in (1, 2, 4)] == [0.677, 0.738, 0.858]


def test_corollary_s1_shift():
    assert T.judge_shift_limit(0.65, 0.092, 0.045) / (1 - 2 * 0.65) == pytest.approx(-0.058, abs=5e-4)


def test_proper_divergence_vanishes_only_at_data():
    q = np.array([0.6, 0.4])
    for M in (0, 3, 6):
        assert T.bregman(q, q, M) == pytest.approx(0.0, abs=1e-14)
        assert T.bregman(q, np.array([0.7, 0.3]), M) > 0


def test_running_scale_batch_constant():
    rs = RunningScale(momentum=0.9)
    K, k_y = _group([1, 1, 0, 1, 1, 1, 0, 1], 1)
    out = compute_advantages(preset("sibpo"), K=K[None], k_y=k_y[None], running_scale=rs)
    c = out.scale
    assert torch.allclose(out.advantages.double(), (out.centered / c).float().double(), atol=1e-6)
    assert rs.num_updates == 1
