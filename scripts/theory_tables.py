"""Everything analytic in the paper, printed from the training code (no GPU, ~5 s).

    python scripts/theory_tables.py
Covers: worked example of Section 4.1 / Fig. 2, the three estimators of Fig. 3,
Table 2 'Theory' columns, Appendix A success-count numbers, Eq. (S7) shared-noise
stationary points, Corollary S1.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sibpo.core import theory as T  # noqa: E402
from sibpo.core.advantages import compute_advantages, preset  # noqa: E402
from sibpo.core.sibling_reward import loo_sibling_baseline, sibling_paired_reward  # noqa: E402


def group(outs, y):
    a = torch.tensor(outs)
    return (a[:, None] == a[None]).double(), (a == y).double()


print("== Section 4.1 worked example (G = 8, six contact, record = contact)")
K, ky = group([1, 1, 0, 1, 1, 1, 0, 1], 1)
o = sibling_paired_reward(K, ky)
b = loo_sibling_baseline(K, ky)
for name, i in (("contact", 0), ("no contact", 2)):
    print(f"  {name:10s} omega={o.omega[i]:.2f} rho={o.rho[i]:.2f} r={o.reward[i]:+.2f} b={b[i]:.2f} A={o.reward[i]-b[i]:+.2f}")
print("== Figure 3 advantages (record contact | record no contact)")
for nm, p in (("Flow-GRPO", "single_comparison"), ("GRPO + sibling term", "grpo_plus_sibling"), ("SibPO", "sibpo")):
    row = []
    for y in (1, 0):
        K, ky = group([1, 1, 0, 1, 1, 1, 0, 1], y)
        c = preset(p, clip=None, scale="none") if p == "sibpo" else preset(p, clip=None)
        A = compute_advantages(c, K=K[None], k_y=ky[None]).advantages[0]
        row.append(f"{A[0]:+.2f}/{A[2]:+.2f}")
    print(f"  {nm:20s} contact/no-contact: {row[0]}   |   {row[1]}")
print("== Table 2, theory columns (binary, q = 0.65, G = 8, Rest. at p = 0.95 rel. to M = 0, lambda = 1)")
q, G = 0.65, 8
ref = T.enumerate_binary_update(0.95, q, G, preset("sibpo_m0"))
for name, M, lam in (("Single comparison", 0, 0), ("Success count", 7, 0), ("SibPO, M = 0", 0, 1), ("SibPO, lambda = 0.5", 6, .5),
                     ("SibPO, lambda = 1.5", 6, 1.5), ("SibPO", 6, 1)):
    print(f"  {name:22s} M={M} lam={lam:<4} p*={T.stationary_binary(q, M, lam):.3f}  Rest.={T.restoring_update(q, M, lam):+.2f}")
u = T.enumerate_binary_update(0.95, q, G, preset("sibpo_mean_others"))
print(f"  {'SibPO, group mean':22s} M=6 lam=1    p*={T.stationary_binary_enumerated(q, G, preset('sibpo_mean_others')):.3f}  Rest.={u/ref:+.2f}  (exact enumeration)")
print("== Appendix A: success counts")
print("  binary p* at G = 4, 8, 16:", [round(T.stationary_binary(q, g - 1, 0), 3) for g in (4, 8, 16)])
ql = [0.05, 0.15, 0.30, 0.25, 0.15, 0.10]
for g in (4, 8, 16):
    p = T.success_count_maximizer(ql, g - 1)
    print(f"  landing maximiser G={g:2d}: {np.round(p, 3)}  KS={T.ks_discrete(p, ql):.3f}")
print("  mode KS =", T.ks_discrete(np.eye(6)[2], ql))
print("== Appendix A.6: shared noise k(u) = sigmoid(c + a u), q = 0.65")
print("  M = 0      :", [round(T.shared_noise_stationary(q, a, 0), 3) for a in (1, 2, 4)])
print("  M = 6 (G=8):", [round(T.shared_noise_stationary(q, a, 6), 3) for a in (1, 2, 4)])
print("== Corollary S1: beta -> 0 shift with eps_M = 0.092, eps_D = 0.045:",
      f"{T.judge_shift_limit(q, 0.092, 0.045) / (1 - 2 * q):+.3f} (1 - 2q)")
