"""Checks for M2 domain randomization. Run: uv run python -m unittest -v"""
import unittest

import numpy as np

from grasp.camera import RGBDCamera
from grasp.env import RAND_FULL, STRONG_GRIP, GraspBatch
from grasp.expert import expert_action


def obj_params(env, i):
    m, k = env.models[i], env.kin
    return (env.half[i], m.body_mass[k.obj_body], m.geom_friction[k.obj_geom, 0],
            tuple(m.geom_rgba[k.obj_geom, :3]), tuple(m.cam_pos[m.camera("student").id]))


class TestRandomization(unittest.TestCase):
    def test_off_by_default(self):
        env = GraspBatch(3, seed=0)
        self.assertTrue(all(m is env.m for m in env.models))
        np.testing.assert_allclose(env.half, 0.02)

    def test_values_change_every_episode_and_stay_in_range(self):
        env = GraspBatch(1, seed=1, cfg={"rand": True})
        seen = []
        for _ in range(20):
            env._reset(0)
            h, mass, fr, _, _ = p = obj_params(env, 0)
            self.assertTrue(RAND_FULL["size"][0] <= h <= RAND_FULL["size"][1])
            self.assertTrue(RAND_FULL["mass"][0] <= mass <= RAND_FULL["mass"][1])
            self.assertTrue(RAND_FULL["friction"][0] <= fr <= RAND_FULL["friction"][1])
            self.assertAlmostEqual(env.obj_pos(0)[2], h, places=6)      # resting on the table
            seen.append(p)
        self.assertEqual(len(set(seen)), 20)

    def test_copies_are_independent(self):
        env = GraspBatch(2, seed=2, cfg={"rand": True})
        self.assertIsNot(env.models[0], env.models[1])
        self.assertNotEqual(obj_params(env, 0), obj_params(env, 1))

    def test_subset_randomizes_only_what_is_named(self):
        env = GraspBatch(4, seed=3, cfg={"rand": {"colour": True}})
        for i in range(4):
            h, mass, fr, _, cam = obj_params(env, i)
            self.assertAlmostEqual(h, 0.02)
            self.assertAlmostEqual(mass, env.m.body_mass[env.kin.obj_body])
            self.assertEqual(cam, tuple(env.m.cam_pos[env.m.camera("student").id]))
        self.assertGreater(len({obj_params(env, i)[3] for i in range(4)}), 1)

    def test_camera_draws_each_copy_with_its_own_model(self):
        env = GraspBatch(1, seed=4, cfg={"rand": {"colour": True}})
        cam = RGBDCamera(env.m)
        own = cam(env.data[0], env.models[0]).astype(int)
        base = RGBDCamera(env.m)(env.data[0]).astype(int)                 # default red cube
        self.assertGreater(np.abs(own[:3] - base[:3]).sum(), 0)
        np.testing.assert_array_equal(own[3], base[3])                    # same shape, same depth
        cam.close()

    def test_randomization_uses_the_strong_gripper(self):
        kp = lambda env: -env.m.actuator("actuator8").biasprm[1]
        self.assertEqual(kp(GraspBatch(1, seed=0)), 100.0)
        self.assertEqual(kp(GraspBatch(1, seed=0, cfg={"rand": True})), STRONG_GRIP["grip_kp"])
        self.assertEqual(kp(GraspBatch(1, seed=0, cfg={"rand": True, "model": {"grip_kp": 100.0}})), 100.0)

    def test_expert_handles_randomized_cubes(self):
        env = GraspBatch(8, seed=5, cfg={"rand": True})
        wins = eps = 0
        while eps < 24:
            _, _, done, _, infos = env.step(np.array([expert_action(env, i) for i in range(8)]))
            for i in np.flatnonzero(done):
                eps += 1; wins += infos[i]["success"]
        self.assertGreaterEqual(wins / eps, 0.9)

    def test_smooth_expert_handles_randomized_cubes(self):
        env = GraspBatch(8, seed=6, cfg={"rand": True, "expert_smooth": True})
        wins = eps = 0
        while eps < 24:
            _, _, done, _, infos = env.step(np.array([expert_action(env, i) for i in range(8)]))
            for i in np.flatnonzero(done):
                eps += 1; wins += infos[i]["success"]
        self.assertGreaterEqual(wins / eps, 0.9)

    def test_smooth_expert_height_changes_gradually_with_alignment(self):
        env = GraspBatch(1, seed=0, cfg={"expert_smooth": True})
        obj = env.obj_pos(0)
        zs = []
        for dx in np.linspace(0, 0.03, 31):               # hand 0-3 cm to the side, 8 cm up
            tcp = obj + [dx, 0, 0.08]
            env.tcp_pos = lambda i, t=tcp: t
            env.target[0] = tcp
            zs.append(expert_action(env, 0)[2])
        self.assertLessEqual(np.abs(np.diff(zs)).max(), 0.6)   # old rule: jumps from -1 to 0 at 8 mm

    def test_continue_success_runs_full_episode_and_pays_bonus_once(self):
        from grasp.env import MAX_STEPS
        env = GraspBatch(4, seed=2, cfg={"continue_success": True})
        bonus_steps, ends = np.zeros(4, int), []
        for t in range(MAX_STEPS):
            _, rew, done, tout, infos = env.step(np.array([expert_action(env, i) for i in range(4)]))
            bonus_steps += rew > 9.0                      # only the one-off +10 can push a step past 9
            for i in np.flatnonzero(done):
                ends.append((t + 1, infos[i]["success"], tout[i]))
        self.assertEqual(len(ends), 4)
        for length, success, timed_out in ends:
            self.assertEqual(length, MAX_STEPS)           # success did not end the episode
            self.assertTrue(success and not timed_out)
        np.testing.assert_array_equal(bonus_steps, 1)


if __name__ == "__main__":
    unittest.main()
