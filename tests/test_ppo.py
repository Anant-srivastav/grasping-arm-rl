"""Checks for the learning code. Run: uv run python -m unittest -v"""
import unittest

import numpy as np
import torch

from grasp.evaluate import wilson
from grasp.ppo import PPO, ActorCritic, ObsNorm


class TestPPO(unittest.TestCase):
    def test_obs_norm_matches_numpy_over_batches(self):
        rng = np.random.default_rng(0)
        data = rng.normal([1.0, -3.0, 50.0], [0.1, 2.0, 10.0], (1000, 3)).astype(np.float32)
        norm = ObsNorm(3)
        for chunk in np.split(data, 10):
            norm.update(torch.from_numpy(chunk))
        np.testing.assert_allclose(norm.mean.numpy(), data.mean(0), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(norm.var.numpy(), data.var(0), rtol=1e-3)

    def test_gae_matches_hand_computation(self):
        ppo = PPO(ActorCritic(3, 2), gamma=0.9, lam=0.5)
        rew = torch.tensor([[1.0], [0.0], [2.0]])
        val = torch.tensor([[0.5], [0.4], [0.3]])
        done = torch.tensor([[0.0], [1.0], [0.0]])     # episode ends after step 1
        last = torch.tensor([0.2])
        adv = ppo.advantages(rew, val, done, last).squeeze(-1)
        d2 = 2.0 + 0.9 * 0.2 - 0.3
        d1 = 0.0 - 0.4                                  # no bootstrap across the episode end
        d0 = 1.0 + 0.9 * 0.4 - 0.5
        expect = [d0 + 0.45 * d1, d1, d2]
        np.testing.assert_allclose(adv.numpy(), expect, rtol=1e-6)

    def test_update_runs_and_keeps_std_capped(self):
        torch.manual_seed(0)
        net = ActorCritic(5, 2, init_std=1.0)
        ppo = PPO(net)
        T, N = 8, 4
        obs = torch.randn(T, N, 5)
        with torch.no_grad():
            d = net.dist(obs); act = d.sample(); logp = d.log_prob(act).sum(-1); val = net.value(obs)
        st = ppo.update(obs, act, logp, val, torch.randn(T, N), torch.zeros(T, N), torch.zeros(N))
        self.assertTrue(all(np.isfinite(v) for v in st.values()))
        self.assertLessEqual(net.log_std.max().item(), 0.0)

    def test_wilson_interval(self):
        lo, hi = wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)


if __name__ == "__main__":
    unittest.main()
