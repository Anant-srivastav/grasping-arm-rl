"""Evaluate a saved camera student on the fixed 500-episode test set, with or without camera noise.

    uv run python -m scripts.eval_student runs/dagger_s0/best.pt
    uv run python -m scripts.eval_student runs/dagger_m2_s0/best.pt --cfg '{"rand": true}' \
        --noise '{"depth": 0.01, "dropout": 0.05, "rgb": 8}' --out runs/dagger_m2_s0/test_noisy.json
"""
import argparse
import json

import torch

from grasp.env import GraspBatch
from grasp.evaluate import TEST_SEED, evaluate
from grasp.student import Student
from scripts.train_dagger import StudentPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=TEST_SEED, help="test-set seed; keep fixed across methods")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--noise", default="{}", help='camera noise as JSON: depth (m), dropout (fraction), rgb (0-255)')
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg, noise = json.loads(a.cfg), json.loads(a.noise)
    net = Student()
    net.load_state_dict(torch.load(a.ckpt, weights_only=False)["net"])
    net.eval()
    pol = StudentPolicy(net, GraspBatch(1).m, noise, seed=123)
    res = evaluate(pol, n_env=50, per_env=max(1, a.episodes // 50), seed=a.seed, cfg=cfg, pass_env=True)
    pol.cam.close()
    res.update(policy=a.ckpt, cfg=cfg, noise=noise)
    print(f"{a.ckpt} noise={noise}: success {res['success']:.1%} (95% CI {res['ci95'][0]:.1%}-"
          f"{res['ci95'][1]:.1%}) over {res['episodes']} episodes; lost {res['lost']:.1%}, "
          f"timeout {res['timeout']:.1%}, mean length {res['mean_len']:.0f} steps")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
