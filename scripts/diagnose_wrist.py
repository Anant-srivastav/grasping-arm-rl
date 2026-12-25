"""Why does the wrist camera student time out? Replays the 500 test episodes (clean camera) and saves,
per episode, the cube's starting angle, the outcome and the state just before the end, plus how well
the student's turn matches the teacher's by hand-to-cube angle during the approach.

    python -m scripts.diagnose_wrist runs/dagger_m2_wrist_mix2_s0/best.pt runs/ppo_m2_wrist2_s0/latest.pt \
        --out docs/results/wrist_diagnosis.json
"""
import argparse
import json

import numpy as np
import torch

from grasp.env import GraspBatch
from grasp.evaluate import TEST_SEED
from grasp.expert import expert_action
from grasp.ppo import ActorCritic
from grasp.student import Student
from scripts.train_dagger import StudentPolicy

CFG = {"rand": True, "yaw": True, "wrist": True}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("student")
    ap.add_argument("teacher", help="a PPO checkpoint, or 'scripted' (the smooth scripted teacher)")
    ap.add_argument("--per-env", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    net = Student.from_state_dict(torch.load(a.student, weights_only=False)["net"]).eval()
    teacher = None if a.teacher == "scripted" else ActorCritic.load(a.teacher).eval()
    n = 50
    env = GraspBatch(n, seed=TEST_SEED, cfg={**CFG, "expert_smooth": True})
    pol = StudentPolicy(net, env.m, {}, seed=123)
    start = np.array([np.degrees(env.rel_yaw(i)) for i in range(n)])
    count, eps, turns = np.zeros(n, int), [], []
    while (count < a.per_env).any():
        act = pol(torch.from_numpy(env.obs), env)
        want = (np.array([expert_action(env, i) for i in range(n)]) if teacher is None
                else teacher.act_mean(torch.from_numpy(env.obs)).clamp(-1, 1).numpy())
        st = []
        for i in range(n):
            rel = env.obj_pos(i) - env.tcp_pos(i)
            yaw = float(np.degrees(env.rel_yaw(i)))
            st.append(dict(off_cm=float(100 * np.linalg.norm(rel[:2])), above_cm=float(-100 * rel[2]),
                           yaw=yaw, grasped=env.is_grasped(i), closed=bool(env.grip[i] < 0)))
            if count[i] < a.per_env and env.grip[i] > 0:
                turns.append((yaw, float(np.clip(act[i, 4], -1, 1)), float(want[i, 4])))
        _, _, done, tout, infos = env.step(act)
        for i in np.flatnonzero(done):
            if count[i] < a.per_env:
                count[i] += 1
                eps.append(dict(start=float(start[i]), success=bool(infos[i]["success"]),
                                timeout=bool(tout[i]), **st[i]))
            start[i] = np.degrees(env.rel_yaw(i))
    pol.close()

    ang = np.array([abs(e["start"]) for e in eps])
    win = np.array([e["success"] for e in eps])
    T = np.array(turns)
    out = dict(student=a.student, teacher=a.teacher, episodes=len(eps), success=float(win.mean()),
               by_angle={}, turn_by_angle={}, episodes_detail=eps)
    for lo in range(0, 45, 9):
        m = (ang >= lo) & (ang < lo + 9)
        k = (abs(T[:, 0]) >= lo) & (abs(T[:, 0]) < lo + 9)
        s, w = T[k, 1], T[k, 2]
        big = abs(w) > 0.2
        out["by_angle"][f"{lo}-{lo + 9}"] = dict(success=float(win[m].mean()), episodes=int(m.sum()))
        out["turn_by_angle"][f"{lo}-{lo + 9}"] = dict(
            steps=int(k.sum()), mean_abs_error=float(abs(s - w).mean()), mean_abs_teacher=float(abs(w).mean()),
            mean_abs_student=float(abs(s).mean()), same_direction=float((s * w > 0)[big].mean()))
    f = [e for e in eps if e["timeout"]]
    out["timeouts"] = dict(n=len(f), grasped=sum(e["grasped"] for e in f), closed=sum(e["closed"] for e in f),
                           **{f"median_{k}": float(np.median([abs(e[k]) for e in f]))
                              for k in ("off_cm", "above_cm", "yaw")})
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "episodes_detail"}, indent=1))


if __name__ == "__main__":
    main()
