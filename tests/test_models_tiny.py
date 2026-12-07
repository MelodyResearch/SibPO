"""CPU smoke tests of the three video adapters with tiny random weights (no downloads)."""
import pytest
import torch

from sibpo.models.base import HistoryBatch, seeded_generator
from sibpo.models.registry import build_world_model
from sibpo.models.samplers import gaussian_log_prob


@pytest.mark.parametrize("arch", ["cosmos25", "wan22_ti2v", "cogvideox15"])
@pytest.mark.parametrize("k", [1, 2])
def test_rollout_logprob_grad(arch, k):
    torch.manual_seed(0)
    cfg = dict(arch=arch, tiny=True, height=64, width=64, num_frames=9, num_steps=3, lora_rank=4, guidance_scale=3.0)
    wm = build_world_model(cfg, "cpu", dtype=torch.float32)
    P, G = 2, 3
    hist = HistoryBatch(["a", "b"], torch.rand(P, 5, 3, 64, 64) * 2 - 1, ["x", "y"], k)
    cond = wm.encode(hist).repeat_interleave(G)
    gens = lambda: [seeded_generator("cpu", "t", 0, h, g) for h in hist.ids for g in range(G)]  # noqa: E731
    tr1, tr2 = wm.rollout(cond, generators=gens()), wm.rollout(cond, generators=gens())
    assert torch.allclose(tr1.latents, tr2.latents)                      # reproducible siblings
    assert not torch.allclose(tr1.final[0], tr1.final[1])               # independent noise
    for i in wm.trainable_steps(3):
        logp, kl = wm.transition_logprob(tr1.latents, i, cond)
        assert torch.allclose(logp, tr1.log_probs[:, i], atol=1e-3)      # recomputation matches sampling
        assert float(kl.abs().max()) < 1e-6                             # LoRA starts at the reference
    (-logp.mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in wm.transformer.parameters() if p.requires_grad)
    vid = wm.decode(tr1.final)
    assert vid.shape == (P * G, 9, 64, 64, 3) and vid.dtype == torch.uint8
    if arch != "cogvideox15":
        assert torch.allclose(tr1.final[:, :, :k], cond.cond_latents[:, :, :k])


def test_shared_init_ties_only_x_T():
    cfg = dict(arch="wan22_ti2v", tiny=True, height=64, width=64, num_frames=9, num_steps=3, lora_rank=0, guidance_scale=1.0)
    wm = build_world_model(cfg, "cpu", dtype=torch.float32)
    hist = HistoryBatch(["a"], torch.rand(1, 1, 3, 64, 64) * 2 - 1, ["x"], 1)
    cond = wm.encode(hist).repeat_interleave(3)
    gens = [seeded_generator("cpu", "t", 0, "a", g) for g in range(3)]
    tr = wm.rollout(cond, generators=gens, shared_init=seeded_generator("cpu", "s", 0, "a"))
    assert torch.allclose(tr.latents[0, 0], tr.latents[1, 0])            # same x_T
    assert not torch.allclose(tr.latents[0, -1], tr.latents[1, -1])      # later noise independent


def test_gaussian_logprob_matches_torch():
    x, m, s = torch.randn(4, 3, 5), torch.randn(4, 3, 5), torch.rand(4, 1, 1) + 0.1
    ref = torch.distributions.Normal(m, s.expand_as(m)).log_prob(x).mean(dim=(1, 2))
    assert torch.allclose(gaussian_log_prob(x, m, s), ref, atol=1e-5)
