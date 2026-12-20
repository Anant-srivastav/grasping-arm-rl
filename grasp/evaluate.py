"""Fixed-seed evaluation: every env copy plays exactly `per_env` episodes, so the episode set is
identical between runs and between policies. Success rate comes with a 95% Wilson interval."""
import math

import numpy as np
import torch

from grasp.env import GraspBatch

TEST_SEED = 12345   # the fixed test set: report results on it, never choose models with it
VAL_SEED = 54321    # validation episodes for picking checkpoints during training


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


@torch.no_grad()
def evaluate(policy, n_env=50, per_env=10, seed=TEST_SEED, cfg=None, deterministic=True, pass_env=False):
    """policy(obs_tensor) -> action tensor, or an ActorCritic (uses the mean action if deterministic).
    With pass_env=True it is called as policy(obs_tensor, env), for students that render images."""
    env = GraspBatch(n_env, seed=seed, cfg=cfg)
    if hasattr(policy, "dist"):
        net = policy
        policy = (lambda o: net.act_mean(o)) if deterministic else (lambda o: net.dist(o).sample())
    count = np.zeros(n_env, int)
    wins = lost = timeouts = 0
    lens, ret = [], np.zeros(n_env)
    steps = np.zeros(n_env, int)
    obs = torch.from_numpy(env.obs)
    while (count < per_env).any():
        act = np.asarray(policy(obs, env) if pass_env else policy(obs))
        o, r, done, tout, infos = env.step(act)
        ret += r; steps += 1
        for i in np.flatnonzero(done):
            if count[i] < per_env:
                count[i] += 1
                wins += infos[i]["success"]; lost += infos[i]["lost"]; timeouts += bool(tout[i])
                lens.append(steps[i])
            ret[i] = 0; steps[i] = 0
        obs = torch.from_numpy(o)
    n = n_env * per_env
    lo, hi = wilson(wins, n)
    return dict(success=wins / n, ci95=[lo, hi], episodes=n, lost=lost / n, timeout=timeouts / n,
                mean_len=float(np.mean(lens)))
