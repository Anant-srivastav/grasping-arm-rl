"""M0 smoke test: scripted-grasp success rate, simulation speed, and depth-camera speed."""
import argparse
import time

import mujoco
import numpy as np

from grasp.env import GraspBatch, scripted_action


def scripted_success(n_eps, n_env=8, seed=0, noise=0.0):
    env = GraspBatch(n_env, seed=seed)
    rng = np.random.default_rng(seed + 1)
    phase = [0] * n_env
    wins = eps = steps = 0
    lens, fails = [], {"lost": 0, "timeout": 0}
    t0 = time.time()
    while eps < n_eps:
        acts = []
        for i in range(n_env):
            a, phase[i] = scripted_action(env, i, phase[i], noise, rng)
            acts.append(a)
        _, _, done, tout, infos = env.step(np.array(acts))
        steps += n_env
        for i in np.flatnonzero(done):
            eps += 1
            wins += infos[i]["success"]
            fails["lost"] += infos[i]["lost"]
            fails["timeout"] += bool(tout[i])
            phase[i] = 0
    return wins / eps, eps, fails, steps / (time.time() - t0)


def camera_fps(size=64, frames=200):
    env = GraspBatch(1)
    r = mujoco.Renderer(env.m, size, size)
    r.enable_depth_rendering()
    t0 = time.time()
    for _ in range(frames):
        r.update_scene(env.data[0], camera="student")
        depth = r.render()
    return frames / (time.time() - t0), depth.shape, float(depth.min()), float(depth.max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--no-camera", action="store_true")
    a = ap.parse_args()
    rate, eps, fails, sps = scripted_success(a.episodes, noise=a.noise)
    print(f"scripted grasp: {rate:.1%} success over {eps} episodes (noise {a.noise}); fails {fails}")
    print(f"simulation: {sps:.0f} control steps/s in one process")
    if not a.no_camera:
        fps, shape, lo, hi = camera_fps()
        print(f"depth camera {shape}: {fps:.0f} frames/s, depth range {lo:.2f}-{hi:.2f} m")
