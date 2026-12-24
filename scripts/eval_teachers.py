"""Test the scripted and PPO teachers on the 500-episode test set under every held-out condition,
with success split by how far the cube is turned, and save it all to one JSON (state only, no camera).

    uv run python -m scripts.eval_teachers --out docs/results/teachers.json
"""
import argparse
import json
import os

import numpy as np
import torch

import grasp.env
from grasp.env import GraspBatch
from grasp.evaluate import TEST_SEED, wilson
from grasp.expert import expert_action
from grasp.ppo import ActorCritic

RAND = {"rand": True}
YAW = {"rand": True, "yaw": True}
WRIST = {"rand": True, "yaw": True, "wrist": True}
SMOOTH = {"expert_smooth": True}
RUNS = [   # name, policy, cfg
    ("scripted_smooth/plain", "scripted", {**RAND, **SMOOTH}),
    ("scripted_smooth/cylinders", "scripted", {**RAND, **SMOOTH, "rand_extra": {"cylinder": 1.0}}),
    ("scripted_smooth/small", "scripted", {**RAND, **SMOOTH, "rand_extra": {"size": [0.0125, 0.015]}}),
    ("scripted_smooth/large", "scripted", {**RAND, **SMOOTH, "rand_extra": {"size": [0.025, 0.03]}}),
    ("scripted_smooth/table_shove", "scripted", {**RAND, **SMOOTH, "shove": {"at": [5, 15], "speed": [0.7, 1.2]}}),
    ("scripted_smooth/held_shove", "scripted", {**RAND, **SMOOTH, "shove": {"held": True, "speed": [1.0, 2.0]}}),
    ("scripted_smooth/rotated", "scripted", {**YAW, **SMOOTH}),
    ("scripted_smooth/rotated_wrist", "scripted", {**WRIST, **SMOOTH}),
    ("ppo_m2_cs_s0_best/rotated", "runs/ppo_m2_cs_s0/best.pt", YAW),
    ("ppo_m2_wrist_s0_latest/rotated_wrist", "runs/ppo_m2_wrist_s0/latest.pt", WRIST),
    ("ppo_m2_wrist2_s0_latest/rotated_wrist", "runs/ppo_m2_wrist2_s0/latest.pt", WRIST),
    ("ppo_m2_wrist2_s0_best/rotated_wrist", "runs/ppo_m2_wrist2_s0/best.pt", WRIST),
]


def run(policy, cfg, n_env=50, per_env=10):
    # the first wrist teacher was trained and tested with a 60-degree wrist limit; it is 50 since
    grasp.env.WRIST_LIM = np.radians(60 if "ppo_m2_wrist_s0" in policy else 50)
    env = GraspBatch(n_env, seed=TEST_SEED, cfg=cfg)
    if policy == "scripted":
        def act():
            return np.array([expert_action(env, i) for i in range(n_env)])
    else:
        net = ActorCritic.load(policy)
        net.eval()

        def act():
            with torch.no_grad():
                return net.act_mean(torch.from_numpy(env.obs)).numpy()
    turned = np.array([abs(np.degrees(env.obj_yaw(i))) for i in range(n_env)])
    count, rows = np.zeros(n_env, int), []
    while (count < per_env).any():
        _, _, done, tout, infos = env.step(act())
        for i in np.flatnonzero(done):
            if count[i] < per_env:
                count[i] += 1
                rows.append((turned[i], infos[i]["success"], bool(tout[i])))
            turned[i] = abs(np.degrees(env.obj_yaw(i)))
    r = np.array(rows, float)
    lo, hi = wilson(r[:, 1].sum(), len(r))
    out = dict(success=r[:, 1].mean(), ci95=[lo, hi], episodes=len(r), timeout=r[:, 2].mean(),
               policy=policy, cfg=cfg)
    if cfg.get("yaw"):
        out["by_angle"] = {}
        for a in range(0, 45, 9):
            m = (r[:, 0] >= a) & (r[:, 0] < a + 9)
            out["by_angle"][f"{a}-{a + 9}"] = dict(success=r[m, 1].mean(), episodes=int(m.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/teachers.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, policy, cfg in RUNS:
        if name in res:
            continue
        res[name] = run(policy, cfg)
        print(f"{name}: {res[name]['success']:.1%}", flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
