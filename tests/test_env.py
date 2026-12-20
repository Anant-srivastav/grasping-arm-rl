"""Checks for the grasping environment. Run: uv run python -m unittest -v"""
import unittest

import numpy as np

from grasp.env import MAX_STEPS, OBS_DIM, GraspBatch, scripted_action


class TestEnv(unittest.TestCase):
    def test_obs_shape_and_finite(self):
        env = GraspBatch(3, seed=0)
        obs, rew, done, tout, infos = env.step(np.zeros((3, 4)))
        self.assertEqual(obs.shape, (3, OBS_DIM))
        self.assertTrue(np.isfinite(obs).all() and np.isfinite(rew).all())

    def test_ik_moves_tcp_in_commanded_direction(self):
        for axis in range(3):
            env = GraspBatch(1, seed=1)
            start = env.tcp_pos(0)
            a = np.zeros(4); a[axis] = 1.0; a[3] = 1.0
            for _ in range(5):                   # the arm lags its target: ~1.5 cm per step
                env.step(a[None])
            moved = env.tcp_pos(0) - start
            self.assertGreater(moved[axis], 0.06, f"axis {axis}: {moved}")
            self.assertLess(np.abs(np.delete(moved, axis)).max(), 0.02, f"axis {axis}: {moved}")

    def test_hand_stays_pointing_down(self):
        env = GraspBatch(1, seed=2)
        rng = np.random.default_rng(0)
        for _ in range(40):
            env.step(rng.uniform(-1, 1, (1, 4)))
        R = env.data[0].site_xmat[env.kin.tcp].reshape(3, 3)
        self.assertGreater(-R[2, 2], 0.98)        # TCP z-axis points at the floor

    def test_no_success_without_grasp(self):
        """Random actions should essentially never count as a success (reward-hacking check)."""
        env = GraspBatch(8, seed=3)
        rng = np.random.default_rng(1)
        wins = 0
        for _ in range(MAX_STEPS * 3):
            _, _, done, _, infos = env.step(rng.uniform(-1, 1, (8, 4)))
            wins += sum(infos[i]["success"] for i in np.flatnonzero(done))
        self.assertEqual(wins, 0)

    def test_scripted_grasp_succeeds(self):
        env = GraspBatch(8, seed=4)
        phase, wins, eps = [0] * 8, 0, 0
        while eps < 40:
            acts = []
            for i in range(8):
                a, phase[i] = scripted_action(env, i, phase[i])
                acts.append(a)
            _, _, done, _, infos = env.step(np.array(acts))
            for i in np.flatnonzero(done):
                eps += 1; wins += infos[i]["success"]; phase[i] = 0
        self.assertGreaterEqual(wins / eps, 0.9)


if __name__ == "__main__":
    unittest.main()
