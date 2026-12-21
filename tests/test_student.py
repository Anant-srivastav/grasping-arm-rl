"""Checks for the camera student. Run: uv run python -m unittest -v"""
import unittest

import numpy as np
import torch

from grasp.camera import RGBDCamera
from grasp.env import GraspBatch
from grasp.expert import expert_action
from grasp.student import PROPRIO_IDX, SpatialSoftmax, Student, random_shift


class TestStudent(unittest.TestCase):
    def test_student_inputs_do_not_contain_the_cube(self):
        """Moving only the cube must not change the student's non-image inputs."""
        env = GraspBatch(1, seed=0)
        before = env._obs(0)[PROPRIO_IDX].copy()
        q = env.kin.obj_qadr
        env.data[0].qpos[q:q + 2] += [0.05, -0.04]
        import mujoco
        mujoco.mj_forward(env.m, env.data[0])
        after = env._obs(0)[PROPRIO_IDX]
        np.testing.assert_array_equal(before, after)
        self.assertFalse(np.array_equal(env._obs(0)[18:21], before[15:18]))   # the cube did move

    def test_random_shift_moves_whole_image_by_at_most_pad(self):
        img = torch.zeros(16, 4, 64, 64, dtype=torch.uint8)
        img[:, :, 30, 30] = 255                              # one bright pixel
        out = random_shift(img, pad=4)
        self.assertEqual(out.dtype, torch.uint8)
        for b in range(16):
            ys, xs = torch.nonzero(out[b, 0] == 255, as_tuple=True)
            self.assertEqual(len(ys), 1)                     # moved, not smeared
            self.assertLessEqual(abs(ys.item() - 30), 4); self.assertLessEqual(abs(xs.item() - 30), 4)
            self.assertTrue(torch.equal(out[b, 0] == 255, out[b, 3] == 255))   # RGB and depth move together

    def test_spatial_softmax_finds_the_peak(self):
        x = torch.full((1, 1, 9, 9), -50.0)
        x[0, 0, 2, 6] = 50.0                              # row 2 (y), column 6 (x)
        ex, ey = SpatialSoftmax()(x)[0]
        self.assertAlmostEqual(ex.item(), -1 + 2 * 6 / 8, places=4)
        self.assertAlmostEqual(ey.item(), -1 + 2 * 2 / 8, places=4)

    def test_camera_and_forward_shapes(self):
        env = GraspBatch(2, seed=1)
        cam = RGBDCamera(env.m)
        img = np.stack([cam(d) for d in env.data])
        self.assertEqual(img.shape, (2, 4, 64, 64))
        self.assertEqual(img.dtype, np.uint8)
        out = Student()(torch.from_numpy(img), torch.from_numpy(env.obs[:, PROPRIO_IDX]))
        self.assertEqual(tuple(out.shape), (2, 4))
        cam.close()

    def test_camera_noise_changes_the_image_only_where_asked(self):
        env = GraspBatch(1, seed=2)
        clean = RGBDCamera(env.m)(env.data[0]).astype(int)
        noisy = RGBDCamera(env.m, noise=0.01, dropout=0.05, rgb_noise=8, seed=1)(env.data[0]).astype(int)
        rgb_diff, depth_diff = np.abs(noisy[:3] - clean[:3]), np.abs(noisy[3] - clean[3])
        self.assertTrue(2 < rgb_diff.mean() < 12)               # grain, not a different picture
        self.assertGreater((depth_diff > 0).mean(), 0.3)       # most depth pixels jitter
        self.assertGreater((noisy[3] == 255).mean(), (clean[3] == 255).mean() + 0.03)   # dead pixels read 'far'

    def test_expert_succeeds_and_recovers(self):
        env = GraspBatch(8, seed=4)
        wins = eps = 0
        while eps < 24:
            _, _, done, _, infos = env.step(np.array([expert_action(env, i) for i in range(8)]))
            for i in np.flatnonzero(done):
                eps += 1; wins += infos[i]["success"]
        self.assertGreaterEqual(wins / eps, 0.9)


if __name__ == "__main__":
    unittest.main()


class TestTeachers(unittest.TestCase):
    def test_ppo_teacher_labels_are_the_clipped_mean_action_and_drive_the_rollout(self):
        import os, tempfile
        from grasp.env import N_ACT, OBS_DIM
        from grasp.ppo import ActorCritic
        from scripts.train_dagger import StudentPolicy, ppo_teacher, rollout
        torch.manual_seed(0)
        net = ActorCritic(OBS_DIM, N_ACT)
        net.actor[-1].weight.data.normal_(0, 1.0)             # large outputs, so clipping matters
        path = os.path.join(tempfile.mkdtemp(), "t.pt")
        torch.save(dict(net=net.state_dict()), path)
        teacher = ppo_teacher(path)
        env = GraspBatch(2, seed=0)
        a = teacher(env)
        with torch.no_grad():
            want = net.act_mean(torch.from_numpy(env.obs)).clamp(-1, 1).numpy()
        np.testing.assert_allclose(a, want, atol=1e-6)
        self.assertTrue((np.abs(a) == 1).any())
        pol = StudentPolicy(Student(), env.m)
        seen = []
        def spy(e):
            out = teacher(e); seen.append(out); return out
        I, P, A, _ = rollout(env, pol, 1.0, 1, np.random.default_rng(0), teacher_fn=spy)
        pol.cam.close()
        np.testing.assert_array_equal(A, np.concatenate(seen))   # every label is the teacher's action


    def test_noise_mix_gives_noisy_images_to_the_first_copies_only(self):
        from scripts.train_dagger import StudentPolicy
        env = GraspBatch(4, seed=0)
        clean = StudentPolicy(Student(), env.m)
        mixed = StudentPolicy(Student(), env.m, dict(depth=0.01, dropout=0.05, rgb=8.0, mix=0.5))
        a, b = clean.images(env), mixed.images(env)
        clean.close(); mixed.close()
        for i in (0, 1):
            self.assertFalse(np.array_equal(a[i], b[i]))     # noisy
        for i in (2, 3):
            np.testing.assert_array_equal(a[i], b[i])        # clean

    def test_first_frame_matches_later_frames(self):
        env = GraspBatch(1, seed=0)
        cam = RGBDCamera(env.m)
        a, b = cam(env.data[0]), cam(env.data[0])
        cam.close()
        np.testing.assert_array_equal(a, b)

