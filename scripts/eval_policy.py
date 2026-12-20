"""Evaluate a saved policy (or the scripted controller) on the fixed 500-episode test set.

    uv run python -m scripts.eval_policy runs/ppo_s0/best.pt
    uv run python -m scripts.eval_policy scripted
"""
import argparse
import json

import numpy as np
import torch

from grasp.env import N_ACT, OBS_DIM, scripted_action
from grasp.evaluate import evaluate
from grasp.ppo import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="checkpoint path, or 'scripted'")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=12345, help="test-set seed; keep fixed across methods")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of using the mean")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--out", default="", help="write the result as JSON here")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    per_env = max(1, a.episodes // 50)

    if a.policy == "scripted":
        res = evaluate_scripted(per_env, a.seed, cfg)
    else:
        net = ActorCritic(OBS_DIM, N_ACT)
        net.load_state_dict(torch.load(a.policy, weights_only=False)["net"])
        net.eval()
        res = evaluate(net, n_env=50, per_env=per_env, seed=a.seed, cfg=cfg, deterministic=not a.stochastic)
    res["policy"] = a.policy
    print(f"{a.policy}: success {res['success']:.1%} (95% CI {res['ci95'][0]:.1%}-{res['ci95'][1]:.1%}) "
          f"over {res['episodes']} episodes; lost {res['lost']:.1%}, timeout {res['timeout']:.1%}, "
          f"mean length {res['mean_len']:.0f} steps")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


def evaluate_scripted(per_env, seed, cfg):
    """Same test set as evaluate(): the controller needs env access, so it runs its own loop."""
    from grasp.env import GraspBatch
    from grasp.evaluate import wilson
    n_env = 50
    env = GraspBatch(n_env, seed=seed, cfg=cfg)
    phase, count = [0] * n_env, np.zeros(n_env, int)
    wins = lost = tout_n = 0
    lens, steps = [], np.zeros(n_env, int)
    while (count < per_env).any():
        acts = []
        for i in range(n_env):
            act, phase[i] = scripted_action(env, i, phase[i])
            acts.append(act)
        _, _, done, tout, infos = env.step(np.array(acts))
        steps += 1
        for i in np.flatnonzero(done):
            if count[i] < per_env:
                count[i] += 1
                wins += infos[i]["success"]; lost += infos[i]["lost"]; tout_n += bool(tout[i])
                lens.append(steps[i])
            phase[i] = 0; steps[i] = 0
    n = n_env * per_env
    lo, hi = wilson(wins, n)
    return dict(success=wins / n, ci95=[lo, hi], episodes=n, lost=lost / n, timeout=tout_n / n,
                mean_len=float(np.mean(lens)))


if __name__ == "__main__":
    main()
