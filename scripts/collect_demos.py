"""Record scripted-grasp demonstrations for behavior cloning (M3).

Keeps only successful episodes. Also records how many environment steps the collection cost,
failed attempts included (`cost[k-1]` = steps spent to get the first k demos), so demos and RL
can be compared at equal environment steps.

    uv run python -m scripts.collect_demos --episodes 400 --out demos/demos_400.npz
"""
import argparse
import json
import os

import numpy as np

from grasp.env import GraspBatch, scripted_action

DEMO_SEED = 1000   # different from the test-set seed (12345) and the PPO training seeds


def collect(n_success, noise=0.3, n_env=16, seed=DEMO_SEED):
    env = GraspBatch(n_env, seed=seed)
    rng = np.random.default_rng(seed + 1)
    phase = [0] * n_env
    buf_o = [[] for _ in range(n_env)]
    buf_a = [[] for _ in range(n_env)]
    episodes, cost, attempts, env_steps = [], [], 0, 0
    while len(episodes) < n_success:
        obs = env.obs.copy()
        acts = np.zeros((n_env, 4))
        for i in range(n_env):
            acts[i], phase[i] = scripted_action(env, i, phase[i], noise, rng)
            buf_o[i].append(obs[i])
            buf_a[i].append(acts[i].copy())
        _, _, done, _, infos = env.step(acts)
        env_steps += n_env
        for i in np.flatnonzero(done):
            attempts += 1
            if infos[i]["success"] and len(episodes) < n_success:
                episodes.append((np.array(buf_o[i], np.float32), np.array(buf_a[i], np.float32)))
                cost.append(env_steps)          # env steps spent when this demo was kept
            buf_o[i], buf_a[i], phase[i] = [], [], 0
    lens = np.array([len(o) for o, _ in episodes])
    meta = dict(episodes=len(episodes), attempts=attempts, success_rate=len(episodes) / attempts,
                env_steps=env_steps, transitions=int(lens.sum()), noise=noise, seed=seed)
    return (np.concatenate([o for o, _ in episodes]), np.concatenate([a for _, a in episodes]),
            np.concatenate([[0], np.cumsum(lens)[:-1]]), lens, np.array(cost), meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400, help="successful episodes to keep")
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=DEMO_SEED)
    ap.add_argument("--out", default="demos/demos_400.npz")
    a = ap.parse_args()
    obs, act, starts, lens, cost, meta = collect(a.episodes, a.noise, seed=a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, obs=obs, act=act, ep_start=starts, ep_len=lens, cost=cost,
                        meta=json.dumps(meta))
    print(f"saved {a.out}: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
