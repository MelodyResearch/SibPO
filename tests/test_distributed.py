"""Exercise replica initialization and optimizer updates in the CPU trainer."""
import os
from pathlib import Path
import subprocess
import sys


def worker():
    import torch
    import torch.distributed as dist
    from sibpo.config import load_config
    from sibpo.train.common import all_reduce_grads
    from sibpo.train.rl_trainer import RLTrainer

    cfg = load_config("tiny_wan22_ti2v", "sibpo", "tiny",
                      ["train.num_updates=2", "train.P=2", "train.G=4"])
    trainer = RLTrainer(cfg)

    def identical(tensors):
        values = torch.cat([t.detach().reshape(-1).float() for t in tensors])
        ref = values.clone()
        dist.broadcast(ref, 0)
        torch.testing.assert_close(values, ref, atol=0, rtol=0)

    try:
        identical(trainer.params)
        observations = torch.tensor([1., 2., 3., 4., 5., 6., 7., 100.], dtype=torch.float64)
        expected = observations.clamp_max(torch.quantile(observations, .98)).mean().item()
        actual = trainer.running._batch_stat(observations.chunk(2)[trainer.rank])
        assert abs(actual - expected) < 1e-14
        for step in range(2):
            batch = trainer.sampler.batch(step)
            trajs, _, _, adv = trainer.collect(step, batch)
            noise = trajs[0].latents[:, 0].flatten(1)
            assert torch.unique(noise, dim=0).size(0) == trainer.G
            stats = trainer.update(step, trajs, adv)
            assert stats["grad_norm"] > 0
            identical(trainer.params)
            for key in ("exp_avg", "exp_avg_sq"):
                identical([state[key] for state in trainer.opt.state.values()])

        # Fixed-input score-function loss, split over ranks versus one global mean.
        from sibpo.core.advantages import compute_advantages, preset
        draws = torch.tensor([[0, 0, 1, 2], [2, 1, 1, 2]])
        targets = torch.tensor([[0], [1]])
        def gradient(x, y):
            logits = torch.zeros(3, dtype=torch.float64, requires_grad=True)
            a = compute_advantages(preset("sibpo", scale="none", clip=None),
                                   K=x[:, :, None] == x[:, None, :], k_y=x == y)
            loss = -(logits.log_softmax(0)[x] * a.advantages).mean()
            loss.backward()
            return logits
        local = gradient(draws[trainer.rank:trainer.rank+1], targets[trainer.rank:trainer.rank+1])
        all_reduce_grads([local], trainer.world)
        torch.testing.assert_close(local.grad, gradient(draws, targets).grad, atol=1e-14, rtol=0)
    finally:
        dist.destroy_process_group()


def test_two_rank_training(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", PYTHONPATH=str(root),
               SIBPO_DATA=str(tmp_path / "data"), SIBPO_OUT=str(tmp_path / "out"),
               OMP_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
    subprocess.run([sys.executable, "tests/make_tiny_data.py", "--root", env["SIBPO_DATA"]],
                   cwd=root, env=env, check=True)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=c10d",
                    "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
                    "--nproc-per-node=2", __file__], cwd=root, env=env, check=True, timeout=180)


if __name__ == "__main__":
    worker()
