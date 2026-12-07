"""Unit tests for SibPO optimization tricks (Dual-Clip PPO, annealed ordinal kernel,
order warmup, unreadable isolation, and multi-cell policy convergence under landing delay)."""
import pytest
import torch

from sibpo.core.advantages import RunningScale, compute_advantages, preset
from sibpo.core.optimization import (
    OptimizationConfig,
    cosine_anneal_alpha,
    dual_clip_ppo_loss,
    polynomial_order_weights,
    shaped_matching_kernels,
)


def test_dual_clip_caps_negative_advantage_surges():
    adv = torch.tensor([-2.0])
    ratio = torch.tensor([10.0])  # huge off-policy surge on negative advantage
    # Standard PPO (dual_clip_c=None) gives -(-2.0) * 10 = +20.0 (unbounded!)
    loss_std = dual_clip_ppo_loss(adv, ratio, clip_range=0.2, dual_clip_c=None)
    assert float(loss_std) == pytest.approx(20.0)
    # Dual-clip PPO caps at -3.0 * (-2.0) = +6.0
    loss_dual = dual_clip_ppo_loss(adv, ratio, clip_range=0.2, dual_clip_c=3.0)
    assert float(loss_dual) == pytest.approx(6.0)


def test_annealed_ordinal_kernel_breaks_delay_deadzone_and_anneals_to_indicator():
    opt = OptimizationConfig(enabled=True, kernel_anneal_updates=30, kernel_init_alpha=0.3, kernel_tau=2.0)
    # All 4 siblings land late at cells [7, 8, 9, 9] while record is cell 3
    cells = torch.tensor([[7, 8, 9, 9]])
    rec = torch.tensor([3])
    d_rec = [(cells[0] - rec[0]).abs().float()]
    d_sib = [(cells[0, :, None] - cells[0, None, :]).abs().float()]
    K0, ky0, _ = shaped_matching_kernels(cells, rec, d_rec, d_sib, [10], update=0, opt=opt)
    # Closest sibling (cell 7) receives strictly larger record agreement than cell 9
    assert float(ky0[0, 0]) > float(ky0[0, 2]) > 0.0
    # After anneal horizon, kernel reduces exactly to binary indicator
    K_end, ky_end, _ = shaped_matching_kernels(cells, rec, d_rec, d_sib, [10], update=35, opt=opt)
    assert float(ky_end.abs().max()) == 0.0
    assert torch.allclose(K_end, (cells[:, :, None] == cells[:, None, :]).double())


def test_unreadable_isolation_prevents_reward_hacking():
    opt = OptimizationConfig(enabled=True, kernel_anneal_updates=0, isolate_unreadable=True, unreadable_penalty=0.25)
    # Two unreadable siblings (cell 9) and two valid siblings (cell 2), record = 2
    cells = torch.tensor([[9, 9, 2, 2]])
    rec = torch.tensor([2])
    K, ky, pen = shaped_matching_kernels(cells, rec, None, None, [9], update=50, opt=opt)
    assert float(K[0, 0, 1]) == 0.0  # unreadable pair does not count as agreeing siblings
    assert float(pen[0, 0]) == pytest.approx(-0.25) and float(pen[0, 2]) == 0.0


def test_delayed_multicell_policy_convergence_with_optimization():
    """Tabular policy starting with severe landing delay (all mass on cells 6-7 vs target cells 1-4):
    optimized SibPO converges rapidly to Q_h while Flow-GRPO collapses onto the mode."""
    torch.manual_seed(42)
    q = torch.tensor([0.0, 0.15, 0.35, 0.30, 0.20, 0.0, 0.0, 0.0], dtype=torch.float64)
    n_cells, G = len(q), 8

    def run_policy(mode: str, steps: int = 120):
        # Start heavily delayed in cells 6 & 7 (zero overlap with target q!)
        logits = torch.tensor([-4.0, -4.0, -4.0, -4.0, -4.0, -1.0, 1.5, 2.0], dtype=torch.float64, requires_grad=True)
        opt_adam = torch.optim.Adam([logits], lr=0.12)
        rs = RunningScale(momentum=0.9, debiased=True, winsor_quantile=0.98)
        opt_cfg = OptimizationConfig(enabled=(mode == "sibpo_opt"), kernel_anneal_updates=40, kernel_init_alpha=0.35,
                                     kernel_tau=2.0, order_warmup_updates=25)
        for u in range(steps):
            P = 32
            probs = torch.softmax(logits, dim=0)
            cells = torch.multinomial(probs, P * G, replacement=True).view(P, G)
            rec = torch.multinomial(q, P, replacement=True)
            d_rec = [(cells[p] - rec[p]).abs().float() for p in range(P)]
            d_sib = [(cells[p, :, None] - cells[p, None, :]).abs().float() for p in range(P)]
            if mode == "fgrpo":
                adv = compute_advantages(preset("flow_grpo", clip=5.0), d_y=torch.stack(d_rec)).advantages.double()
            else:
                K, ky, pen = shaped_matching_kernels(cells, rec, d_rec, d_sib, [99] * P, u, opt_cfg)
                ow = polynomial_order_weights(G - 2, u, opt_cfg.order_warmup_updates) if mode == "sibpo_opt" else None
                adv = compute_advantages(preset("sibpo", clip=5.0), K=K, k_y=ky, running_scale=rs,
                                         order_weights=ow, additive_penalty=pen if mode == "sibpo_opt" else None).advantages.double()
            logp = torch.log_softmax(logits, dim=0)[cells]
            loss = -(adv.detach() * logp).mean()
            opt_adam.zero_grad()
            loss.backward()
            opt_adam.step()
        p_final = torch.softmax(logits.detach(), dim=0)
        ks = float(torch.max(torch.abs(torch.cumsum(p_final, 0) - torch.cumsum(q, 0))))
        return p_final, ks

    _, ks_naive = run_policy("sibpo_naive")
    _, ks_fgrpo = run_policy("fgrpo")
    p_opt, ks_opt = run_policy("sibpo_opt")
    assert ks_opt < 0.08
    assert ks_opt < ks_naive and ks_opt < ks_fgrpo


def test_schulman_k3_kl_nonnegative_and_zero_at_ref():
    from sibpo.core.optimization import schulman_k3_kl
    lp = torch.tensor([-1.2, -0.5, -3.4], requires_grad=True)
    ref = torch.tensor([-1.2, -0.8, -2.1])
    kl = schulman_k3_kl(lp, ref)
    assert torch.all(kl >= 0.0)
    assert float(kl[0].item()) == pytest.approx(0.0, abs=1e-7)


def test_multiscale_characteristic_kernel_stationary_point():
    from sibpo.core.optimization import multiscale_characteristic_kernel
    from sibpo.core.sibling_reward import sibling_paired_reward
    d_zero = torch.zeros((1, 4, 4))
    dy_zero = torch.zeros((1, 4))
    K, ky = multiscale_characteristic_kernel(d_zero, dy_zero, 0.2, d_zero, dy_zero, 0.3, perc_weight=0.4)
    out = sibling_paired_reward(K, ky, M=2, lam=1.0)
    assert torch.allclose(out.reward, torch.zeros_like(out.reward), atol=1e-6)


def test_entropy_token_weights_unit_mean():
    from sibpo.core.optimization import entropy_token_weights
    logits = torch.randn(3, 16, 64)
    mask = torch.ones(3, 16)
    mask[:, -4:] = 0
    w = entropy_token_weights(logits, mask)
    assert float((w.sum() / mask.sum()).item()) == pytest.approx(1.0, rel=1e-4)
    assert float(w[:, -4:].abs().max().item()) == 0.0


def test_advantage_flow_weights_normalized_and_monotone():
    from sibpo.core.optimization import advantage_flow_weights
    import torch
    a = torch.tensor([-1.2, -0.4, 0.1, 0.9, 1.8])
    w = advantage_flow_weights(a, temp=0.85, positive_only=True)
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-5)
    assert float(w[-1]) > float(w[-2]) > float(w[-3])
    assert float(w[0]) < 1e-3
