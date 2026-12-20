"""M4 experiment: plain BC vs DAgger for the camera student, clean and noisy camera, at equal data.

Plain BC is the DAgger script with the teacher always driving (beta fixed at 1): same episodes per
round, same total samples, same training schedule and the same starting states. The only
difference is whose mistakes the data covers.

Conditions:
  clean        - trained and tested with a clean camera
  noisy        - trained and tested with NOISY (depth jitter, dead depth pixels, RGB grain)
  clean->noisy - the clean models, re-tested with NOISY (no retraining): robustness to unseen noise

Runs one job at a time at low priority, skips jobs that already have results (stop and resume
freely), then writes runs/cmp/summary.md.

    uv run python -m scripts.compare_noise                     # full grid: 12 trainings + 6 re-tests
    uv run python -m scripts.compare_noise --summary-only      # just rebuild the table
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

NOISY = {"depth": 0.01, "dropout": 0.05, "rgb": 8.0}   # ~1 cm depth jitter at 0.7 m, 5% dead pixels
METHODS = {"bc": ["--beta0", "1", "--beta-decay", "1"], "dagger": []}
TRAIN_CONDS = {"clean": {}, "noisy": NOISY}


def noise_args(n):
    return ["--depth-noise", str(n.get("depth", 0)), "--dropout", str(n.get("dropout", 0)),
            "--rgb-noise", str(n.get("rgb", 0))]


def run_dir(root, cond, method, seed):
    return os.path.join(root, f"{cond}_{method}_s{seed}")


def train_job(a, cond, method, seed):
    out = run_dir(a.root, cond, method, seed)
    if os.path.exists(os.path.join(out, "test.json")):
        print(f"skip {out} (done)", flush=True)
        return
    os.makedirs(out, exist_ok=True)
    cmd = ["nice", "-n", "10", sys.executable, "-m", "scripts.train_dagger", "--run", out,
           "--seed", str(seed), "--iters", str(a.iters), "--eps-first", str(a.eps_first),
           "--eps-per-iter", str(a.eps_per_iter), "--epochs", str(a.epochs),
           "--eval-episodes", str(a.eval_episodes), "--final-episodes", str(a.final_episodes),
           "--method", method, *noise_args(TRAIN_CONDS[cond]), *METHODS[method]]
    print("run:", " ".join(cmd[3:]), flush=True)
    with open(os.path.join(out, "stdout.txt"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("  ->", json.load(open(os.path.join(out, "test.json")))["success"], flush=True)


def retest_job(a, method, seed):
    """Clean-trained model, noisy test camera."""
    src = run_dir(a.root, "clean", method, seed)
    out = run_dir(a.root, "clean-noisy", method, seed)
    if os.path.exists(os.path.join(out, "test.json")) or not os.path.exists(os.path.join(src, "best.pt")):
        return
    import torch
    from grasp.env import GraspBatch
    from grasp.evaluate import evaluate
    from grasp.student import Student
    from scripts.train_dagger import StudentPolicy
    net = Student()
    net.load_state_dict(torch.load(os.path.join(src, "best.pt"))["net"])
    net.eval()
    pol = StudentPolicy(net, GraspBatch(1).m, NOISY, seed=123)
    ev = evaluate(pol, n_env=50, per_env=max(1, a.final_episodes // 50), pass_env=True)
    ev.update(method=method, seed=seed, train_noise={}, eval_noise=NOISY, source=src)
    os.makedirs(out, exist_ok=True)
    json.dump(ev, open(os.path.join(out, "test.json"), "w"), indent=1)
    print(f"retest {out}: {ev['success']:.1%}", flush=True)


def summary(root, seeds):
    rows, table = {}, ["| Condition | Method | Mean success | Per seed | Episodes per seed |", "|---|---|---|---|---|"]
    for cond in ["clean", "noisy", "clean-noisy"]:
        for method in METHODS:
            res = []
            for s in seeds:
                p = os.path.join(run_dir(root, cond, method, s), "test.json")
                if os.path.exists(p):
                    res.append(json.load(open(p)))
            if not res:
                continue
            succ = [r["success"] for r in res]
            rows[f"{cond}/{method}"] = dict(success=succ, mean=float(np.mean(succ)),
                                            ci95=[r["ci95"] for r in res], episodes=res[0]["episodes"])
            label = "clean -> noisy" if cond == "clean-noisy" else cond
            table.append(f"| {label} | {method} | {np.mean(succ):.1%} | "
                         f"{', '.join(f'{x:.1%}' for x in succ)} | {res[0]['episodes']} |")
    md = ("# Camera student: BC vs DAgger, clean vs noisy camera\n\n"
          f"Noisy camera: {json.dumps(NOISY)}. Each seed is tested on the same fixed episode set.\n\n"
          + "\n".join(table) + "\n")
    open(os.path.join(root, "summary.md"), "w").write(md)
    json.dump(rows, open(os.path.join(root, "summary.json"), "w"), indent=1)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/cmp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--eps-first", type=int, default=150)
    ap.add_argument("--eps-per-iter", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--final-episodes", type=int, default=500)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        for seed in a.seeds:                          # seed-major: partial results already compare
            for cond in TRAIN_CONDS:
                for method in METHODS:
                    train_job(a, cond, method, seed)
            for method in METHODS:
                retest_job(a, method, seed)
    summary(a.root, a.seeds)


if __name__ == "__main__":
    main()
