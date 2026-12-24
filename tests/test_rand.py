"""Checks for M2 domain randomization. Run: uv run python -m unittest -v"""
import unittest

import mujoco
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


class TestShapesAndUnseenSizes(unittest.TestCase):
    def test_full_randomization_alone_never_makes_cylinders(self):
        """Trained policies keep the scenes they were trained on: cylinders are opt-in."""
        env = GraspBatch(1, seed=2, cfg={"rand": True})
        for _ in range(20):
            env._reset(0)
            self.assertEqual(env.models[0].geom_type[env.kin.obj_geom], mujoco.mjtGeom.mjGEOM_BOX)

    def test_cylinder_mix_rests_upright_and_switches_back(self):
        env = GraspBatch(1, seed=3, cfg={"rand": True, "rand_extra": {"cylinder": 0.5}})
        types = set()
        for _ in range(16):
            env._reset(0)
            typ = env.models[0].geom_type[env.kin.obj_geom]
            types.add(int(typ))
            for _ in range(10):                          # 0.5 s, gripper open and still
                env._apply(0, np.array([0, 0, 0, 1.0]))
            pos, quat = env.obj_pos(0), env.data[0].xquat[env.kin.obj_body]
            self.assertAlmostEqual(pos[2], env.half[0], delta=0.002)   # resting on its end
            self.assertGreater(abs(quat[0]), 0.999)                    # not tipped over
        self.assertEqual(types, {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)})

    def test_rand_extra_overrides_one_range_and_keeps_the_rest(self):
        env = GraspBatch(1, seed=4, cfg={"rand": True, "rand_extra": {"size": [0.025, 0.03]}})
        self.assertEqual(env.rand["mass"], RAND_FULL["mass"])
        for _ in range(10):
            env._reset(0)
            self.assertTrue(0.025 <= env.half[0] <= 0.03)

    def test_expert_lifts_cylinders_and_unseen_sizes(self):
        for extra in ({"cylinder": 1.0}, {"size": [0.0125, 0.015]}, {"size": [0.025, 0.03]}):
            env = GraspBatch(8, seed=5, cfg={"rand": True, "expert_smooth": True, "rand_extra": extra})
            wins = eps = 0
            while eps < 16:
                _, _, done, _, infos = env.step(np.array([expert_action(env, i) for i in range(env.n)]))
                for i in np.flatnonzero(done):
                    eps += 1; wins += infos[i]["success"]
            self.assertGreaterEqual(wins / eps, 0.9, extra)


class TestShoves(unittest.TestCase):
    def test_table_shove_moves_the_object_once_at_the_drawn_step(self):
        env = GraspBatch(1, seed=6, cfg={"shove": {"at": [3, 3], "speed": [1.0, 1.0]}})
        p0 = env.obj_pos(0)
        park = np.array([[0, 0, 0, 1.0]])
        env.step(park); env.step(park)
        np.testing.assert_allclose(env.obj_pos(0), p0, atol=1e-4)     # not yet
        env.step(park)
        self.assertTrue(env.shoved[0])
        for _ in range(15):
            env.step(park)
        self.assertGreater(np.linalg.norm((env.obj_pos(0) - p0)[:2]), 0.03)   # slid several cm

    def test_held_shove_waits_for_a_lifted_grasp(self):
        env = GraspBatch(1, seed=7, cfg={"shove": {"held": True, "speed": [1.0, 1.0]}})
        for _ in range(60):
            held = env.is_grasped(0) and env.obj_pos(0)[2] - env.z0[0] > 0.05
            was = env.shoved[0]
            env.step(np.array([expert_action(env, 0)]))
            if not was and env.shoved[0]:
                self.assertTrue(env.is_grasped(0) or held)
                return
        self.fail("no shove while held within 60 steps")

    def test_no_shoves_by_default(self):
        env = GraspBatch(1, seed=8, cfg={"rand": True})
        for _ in range(40):
            env.step(np.array([expert_action(env, 0)]))
        self.assertFalse(env.shoved.any())

    def test_shove_probability_skips_some_episodes(self):
        env = GraspBatch(1, seed=9, cfg={"shove": {"at": [2, 2], "speed": [1.0, 1.0], "p": 0.5}})
        got = []
        for _ in range(40):
            env._reset(0)
            got.append(not env.shoved[0])          # True: a shove is still to come
        self.assertTrue(8 < sum(got) < 32)


class TestWrist(unittest.TestCase):
    def test_sizes_grow_only_with_the_wrist(self):
        from grasp.env import N_ACT, OBS_DIM, PROPRIO_IDX, dims, proprio_idx
        self.assertEqual(dims({}), (OBS_DIM, N_ACT))
        self.assertEqual(dims({"wrist": True}), (OBS_DIM + 2, N_ACT + 1))
        self.assertEqual(proprio_idx({}), PROPRIO_IDX)
        self.assertEqual(proprio_idx({"wrist": True}), PROPRIO_IDX + [OBS_DIM])   # hand yaw, not cube yaw
        env = GraspBatch(1, seed=0, cfg={"wrist": True})
        self.assertEqual(env.obs.shape, (1, OBS_DIM + 2))

    def test_wrist_action_turns_the_hand_and_folds_the_cube_angle(self):
        env = GraspBatch(1, seed=1, cfg={"wrist": True})
        for _ in range(4):
            env.step(np.array([[0, 0, 0, 1.0, 1.0]]))       # command +10 degrees a step
        for _ in range(10):
            env.step(np.array([[0, 0, 0, 1.0, 0.0]]))       # then hold: the arm lags its target, like the TCP
        R = env.data[0].site_xmat[env.kin.tcp].reshape(3, 3)
        R0 = env.kin.down
        turned = np.degrees(np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(R0[1, 0], R0[0, 0]))
        self.assertAlmostEqual(np.degrees(env.wyaw[0]), 40, delta=1e-6)
        self.assertAlmostEqual(turned, 40, delta=3)          # the arm follows within a few degrees
        from grasp.env import wrap90
        for a, want in ((50, -40), (-50, 40), (30, 30), (95, 5)):
            self.assertAlmostEqual(np.degrees(wrap90(np.radians(a))), want, places=6)

    def test_expert_with_wrist_lifts_cubes_rotated_near_45_degrees(self):
        env = GraspBatch(8, seed=2, cfg={"rand": True, "yaw": True, "wrist": True, "expert_smooth": True})
        wins = eps = 0
        while eps < 24:
            _, _, done, _, infos = env.step(np.array([expert_action(env, i) for i in range(env.n)]))
            for i in np.flatnonzero(done):
                eps += 1; wins += infos[i]["success"]
        self.assertGreaterEqual(wins / eps, 0.9)

    def test_reach_reward_pays_for_lining_up_the_hand(self):
        env = GraspBatch(1, seed=3, cfg={"wrist": True})
        r0 = env._reward(0)[0]
        env.wyaw[0] = env.obj_yaw(0) + np.radians(40)          # same hand position, hand 40 degrees off
        self.assertLess(env._reward(0)[0], r0)
        plain = GraspBatch(1, seed=3)
        self.assertAlmostEqual(plain._reward(0)[0], GraspBatch(1, seed=3)._reward(0)[0])   # default unchanged

    def test_imitation_loss_trains_every_output(self):
        """The first wrist student never learned to turn: the loss skipped the 5th action."""
        import torch
        from grasp.bc import bc_loss
        for n in (4, 5):
            pred = torch.zeros(6, n, requires_grad=True)
            bc_loss(pred, torch.full((6, n), 0.5)).backward()
            self.assertTrue((pred.grad.abs().sum(0) > 0).all(), n)
        p, t = torch.randn(6, 4), torch.randn(6, 4)          # 4 actions: same value as before the fix
        old = ((p[:, :3] - t[:, :3]) ** 2).mean() + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(
            p[:, 3], (t[:, 3] > 0).float())
        self.assertEqual(bc_loss(p, t).item(), old.item())

    def test_saved_wrist_networks_reload_with_their_sizes(self):
        import os, tempfile, torch
        from grasp.ppo import ActorCritic
        from grasp.student import Student
        p = os.path.join(tempfile.mkdtemp(), "w.pt")
        torch.save(dict(net=ActorCritic(34, 5).state_dict()), p)
        net = ActorCritic.load(p)
        self.assertEqual(net.act_mean(torch.zeros(1, 34)).shape, (1, 5))
        s = Student.from_state_dict(Student(n_act=5, n_proprio=23).state_dict())
        self.assertEqual(s(torch.zeros(1, 4, 64, 64, dtype=torch.uint8), torch.zeros(1, 23)).shape, (1, 5))
