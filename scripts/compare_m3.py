"""M3 experiment: demos vs RL on the plain (non-randomized) task.

  bc      - behavior cloning on 200 scripted demos (~10.8k env steps to collect), 5 seeds
  ppo     - PPO from scratch, --budget env steps, 3 seeds
  bc+ppo  - the BC policy of the same seed, fine-tuned with PPO plus a fading BC loss (DAPG),
            --budget env steps on top of its demos, 3 seeds

Both PPO methods train with --continue-success (success does not end training episodes; see the
README's reward-hacking note) and pick their checkpoint on the validation seed. Every final number
is the chosen checkpoint on the fixed 500-episode test set.

Runs one job at a time at low priority, skips jobs that already have results (stop and resume
freely), then writes runs/m3/summary.md.

    uv run python -m scripts.compare_m3                     # full grid
    uv run python -m scripts.compare_m3 --summary-only      # just rebuild the table
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

from grasp.evaluate import wilson

BUDGETS = [0.25e6, 0.5e6, 1e6, 2e6, 5e6, 10e6]     # env-step marks for the learning-curve table


def run(cmd, log):
    print("run:", " ".join(cmd[3:]), flush=True)
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def py(*args):
    return ["nice", "-n", "10", sys.executable, "-m", *args]


def bc_job(a, seed):
    out = os.path.join(a.root, f"bc_s{seed}")
    if os.path.exists(os.path.join(out, "test.json")):
        return print(f"skip {out} (done)", flush=True)
    os.makedirs(out, exist_ok=True)
    run(py("scripts.train_bc", "--run", out, "--seed", str(seed), "--n-demos", str(a.n_demos),
           "--eval-episodes", str(a.final_episodes)), os.path.join(out, "stdout.txt"))


def ppo_job(a, method, seed):
    out = os.path.join(a.root, f"{method.replace('+', '')}_s{seed}")
    if os.path.exists(os.path.join(out, "test.json")):
        return print(f"skip {out} (done)", flush=True)
    os.makedirs(out, exist_ok=True)
    cmd = py("scripts.train_ppo", "--run", out, "--seed", str(seed), "--workers", str(a.workers),
             "--total-steps", str(a.budget), "--continue-success", "--min-lr", str(a.min_lr))
    if method == "bc+ppo":
        cmd += ["--init", os.path.join(a.root, f"bc_s{seed}", "bc.pt"), "--critic-warmup", "10",
                "--bc-coef", "1.0", "--n-demos", str(a.n_demos), "--finetune-lr", "1e-6"]
    run(cmd, os.path.join(out, "stdout.txt"))
    run(py("scripts.eval_policy", os.path.join(out, "best.pt"), "--episodes", str(a.final_episodes),
           "--out", os.path.join(out, "test.json")), os.path.join(out, "eval.txt"))


def curve(path):
    """Best validation success reached within each budget, from a PPO log (demo steps included).
    None for budgets the run did not reach."""
    recs = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    evals = [(r["steps"] + r.get("demo_env_steps", 0), r["eval_success"]) for r in recs if "eval_success" in r]
    reached = max((r["steps"] + r.get("demo_env_steps", 0) for r in recs), default=0)
    return [max([s for n, s in evals if n <= b], default=None) if reached >= b else None for b in BUDGETS]


def summary(a):
    rows, out = [], {}
    for method, seeds in (("bc", a.bc_seeds), ("ppo", a.seeds), ("bc+ppo", a.seeds)):
        res = []
        for s in seeds:
            d = os.path.join(a.root, f"{method.replace('+', '')}_s{s}")
            t = json.load(open(os.path.join(d, "test.json"))) if os.path.exists(os.path.join(d, "test.json")) else None
            res.append(dict(seed=s, test=t, curve=curve(os.path.join(d, "log.jsonl"))))
        out[method] = res
        done = [r["test"] for r in res if r["test"]]
        if not done:
            rows.append(f"| {method} | - | - | - |")
            continue
        per = ", ".join(f"{r['success']:.1%}" for r in done)
        wins = sum(round(r["success"] * r["episodes"]) for r in done)
        n = sum(r["episodes"] for r in done)
        lo, hi = wilson(wins, n)
        steps = "~10.8k (demos)" if method == "bc" else f"{a.budget / 1e6:g}M" + (" + demos" if method == "bc+ppo" else "")
        rows.append(f"| {method} | {steps} | {per} | {wins / n:.1%} ({lo:.1%}-{hi:.1%}) |")
    lines = [f"# M3: demos vs RL ({a.final_episodes} test episodes per seed)", "",
             "| Method | Env steps | Test success per seed | Pooled (95% CI) |", "|---|---|---|---|", *rows, "",
             "## Learning curves: best validation success reached within each budget (mean over seeds)", "",
             "| Method | " + " | ".join(f"{b / 1e6:g}M" for b in BUDGETS) + " |",
             "|---|" + "---|" * len(BUDGETS)]
    for method in ("ppo", "bc+ppo"):
        cols = []
        for k in range(len(BUDGETS)):
            v = [r["curve"][k] for r in out[method] if r["curve"][k] is not None]
            cols.append(f"{np.mean(v):.0%} (n={len(v)})" if v else "-")
        lines.append(f"| {method} | " + " | ".join(cols) + " |")
    lines += ["", "Curves use the 200-episode validation checks during training (validation seed, not the test set)."]
    os.makedirs(a.root, exist_ok=True)
    open(os.path.join(a.root, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(a.root, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/m3")
    ap.add_argument("--budget", type=float, default=10e6, help="PPO env steps per run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bc-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-demos", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-lr", type=float, default=1e-7)
    ap.add_argument("--final-episodes", type=int, default=500)
    ap.add_argument("--only", choices=["bc", "ppo", "bc+ppo"], nargs="+", default=["bc", "ppo", "bc+ppo"])
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        if "bc" in a.only:
            for s in a.bc_seeds:
                bc_job(a, s)
        for s in a.seeds:                      # seed by seed, so partial results cover all methods
            for m in ("bc+ppo", "ppo"):
                if m in a.only:
                    ppo_job(a, m, s)
    summary(a)


if __name__ == "__main__":
    main()
