"""Figures for the write-up. Each figure is independent and is skipped (with a message) when its
data is missing, so this can be re-run as more runs finish.

    uv run --with matplotlib python scripts/make_figures.py --main runs --m2 ../m2/runs --m3 ../m3/runs --m4 ../m4/runs
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def read_log(path):
    if not os.path.exists(path):
        return []
    recs = []
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:            # a run still writing its last line
            pass
    return recs


def read_json(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):
        return None


def yerr(succ, cis):
    """Asymmetric error bars (in %) from Wilson CIs."""
    s, c = np.array(succ), np.array(cis)
    return 100 * np.clip([s - c[:, 0], c[:, 1] - s], 0, None)   # clip float round-off at 0/100%


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


def smooth(y, k=10):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def fig_bc_demos(a):
    pts = []
    for n in (50, 100, 200, 400):
        for s in (0, 1, 2):
            t = read_json(os.path.join(a.main, f"bc_{n}_s{s}", "test.json"))
            if t:
                pts.append((n, s, t["success"], t["ci95"]))
    if not pts:
        return print("skip bc_demos.png: no runs/bc_*_s*/test.json")
    fig, ax = plt.subplots(figsize=(6, 4))
    offs = {0: -0.04, 1: 0, 2: 0.04}                 # small x jitter in log space so seeds don't overlap
    for s, color in zip((0, 1, 2), ("C0", "C1", "C2")):
        p = [q for q in pts if q[1] == s]
        if p:
            x = [q[0] * 10 ** offs[s] for q in p]
            ax.errorbar(x, [100 * q[2] for q in p], yerr=yerr([q[2] for q in p], [q[3] for q in p]),
                        fmt="o", color=color, capsize=3, label=f"seed {s}")
    ns = sorted({q[0] for q in pts})
    ax.plot(ns, [100 * np.mean([q[2] for q in pts if q[0] == n]) for n in ns], "k--", lw=1,
            alpha=0.6, label="mean over seeds")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("number of scripted demos")
    ax.set_ylabel("test success (%)")
    ax.set_title("BC: seed-to-seed spread is large at equal data")
    ax.legend(loc="upper left")
    save(fig, a.out, "bc_demos.png")


def fig_dagger_iters(a):
    runs = [(os.path.join(a.main, "dagger_s0", "log.jsonl"), "fixed scenes"),
            (os.path.join(a.m2, "dagger_m2_s0", "log.jsonl"), "randomized scenes")]
    runs = [(read_log(p), lab) for p, lab in runs]
    runs = [(r, lab) for r, lab in runs if any("eval_success" in x for x in r)]
    if not runs:
        return print("skip dagger_iters.png: no dagger_s0/log.jsonl with eval_success")
    fig, ax = plt.subplots(figsize=(6, 4))
    for recs, lab in runs:
        recs = [r for r in recs if "eval_success" in r]
        ax.errorbar([r["iter"] for r in recs], [100 * r["eval_success"] for r in recs],
                    yerr=yerr([r["eval_success"] for r in recs], [r["eval_ci95"] for r in recs]),
                    marker="o", capsize=3, label=lab)
    ax.set_xlabel("DAgger iteration (0 = plain BC on expert rollouts)")
    ax.set_ylabel("validation success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("DAgger: validation success per iteration")
    ax.legend(loc="lower right")
    save(fig, a.out, "dagger_iters.png")


def fig_reward_hacking(a):
    recs = [r for r in read_log(os.path.join(a.m2, "ppo_m2_s0", "log.jsonl")) if "ep_return" in r]
    if not recs:
        return print("skip reward_hacking.png: no ppo_m2_s0/log.jsonl")
    fix = read_log(os.path.join(a.m2, "ppo_m2_cs_s0", "log.jsonl"))
    fig, axes = plt.subplots(1, 2 if fix else 1, figsize=(11 if fix else 6, 4), squeeze=False)
    ax = axes[0, 0]
    k = 10
    st = np.array([r["steps"] for r in recs]) / 1e6
    xs = st[k - 1:] if len(st) >= k else st
    ax.plot(xs, smooth([r["ep_return"] for r in recs], k), color="C0")
    ax.set_xlabel("env steps (millions)")
    ax.set_ylabel("episode return", color="C0")
    ax2 = ax.twinx()
    ax2.plot(xs, 100 * smooth([r["train_success"] for r in recs], k), color="C3")
    ax2.set_ylabel("training success (%)", color="C3")
    ax2.set_ylim(-3, 103)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Reward hacking: return rises while success falls")
    if fix:
        ax = axes[0, 1]
        tr = [r for r in fix if "train_success" in r]
        ev = [r for r in fix if "eval_success" in r]
        st = np.array([r["steps"] for r in tr]) / 1e6
        ax.plot(st[k - 1:] if len(st) >= k else st, 100 * smooth([r["train_success"] for r in tr], k),
                color="C3", alpha=0.7, label="training success (smoothed)")
        if ev:
            ax.errorbar([r["steps"] / 1e6 for r in ev], [100 * r["eval_success"] for r in ev],
                        yerr=yerr([r["eval_success"] for r in ev], [r["eval_ci95"] for r in ev]),
                        color="k", marker="o", ms=4, capsize=3, label="validation success")
        ax.set_ylim(-3, 103)
        ax.set_xlabel("env steps (millions)")
        ax.set_ylabel("success (%)")
        ax.set_title("With fix (success does not end the episode)")
        ax.legend(loc="lower right")
    save(fig, a.out, "reward_hacking.png")


def fig_finetune_lr(a):
    runs = [("kl_floor_1e-5", "floor 1e-5 (old)"), ("kl_floor_1e-7", "floor 1e-7"),
            ("kl_ft_1e-6", "floor 1e-7 + actor starts at 1e-6")]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    made = False
    for d, lab in runs:
        ev = [r for r in read_log(os.path.join(a.m3, d, "log.jsonl")) if "eval_success" in r]
        if not ev:
            print(f"  finetune_lr: no eval data in {d}")
            continue
        made = True
        ax.errorbar([r["it"] for r in ev], [100 * r["eval_success"] for r in ev],
                    yerr=yerr([r["eval_success"] for r in ev], [r["eval_ci95"] for r in ev]),
                    marker="o", capsize=3, label=lab)
    if not made:
        plt.close(fig)
        return print("skip finetune_lr.png: no kl_* logs with eval_success")
    ax.axvline(10, color="gray", ls=":", lw=1.5)
    ax.text(9.3, 40, "critic warm-up ends", color="gray", fontsize=8, rotation=90, ha="right")
    ax.set_xlim(left=0)
    ax.set_xlabel("PPO iteration (BC-initialized policy)")
    ax.set_ylabel("validation success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Fine-tuning BC with PPO: effect of the learning rate")
    ax.legend(loc="lower right")
    save(fig, a.out, "finetune_lr.png")


def fig_stiffness(a):
    # numbers from README M2 stiffness table (measured with the scripted expert, 50 episodes per cell)
    kp = [100, 500, 1000, 2000, 4000]
    squeeze = [1.0, 4.9, 9.8, 19.5, 37.8]
    rows = {"100 g cube": [2, 100, 100, 100, 92], "300 g cube": [0, 94, 100, 100, 62],
            "500 g cube": [0, 10, 96, 100, 100], "3 cm cube, 200 g": [0, 67, 100, 100, 29]}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(2000 / 1.25, 2000 * 1.25, color="gold", alpha=0.25, lw=0, label="chosen (2000)")
    for (lab, ys), m in zip(rows.items(), "osD^"):
        ax.plot(kp, ys, marker=m, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(kp, [f"{k}\n({f} N)" for k, f in zip(kp, squeeze)])
    ax.minorticks_off()
    ax.set_xlabel("gripper kp, N/m (squeeze per finger)")
    ax.set_ylabel("scripted-expert success (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("Gripper stiffness: only kp = 2000 grasps every cube")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save(fig, a.out, "stiffness.png")


def fig_m3_curves(a):
    root = os.path.join(a.m3, "m3")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    made = False
    for method, lab, color in (("ppo", "PPO from scratch", "C0"), ("bcppo", "BC + PPO (demo steps included)", "C1")):
        curves = []
        for p in sorted(glob.glob(os.path.join(root, f"{method}_s*", "log.jsonl"))):
            ev = [r for r in read_log(p) if "eval_success" in r]
            if ev:
                x = np.array([r["steps"] + r.get("demo_env_steps", 0) for r in ev], float)
                y = 100 * np.array([r["eval_success"] for r in ev])
                curves.append((x, y))
                ax.plot(x, y, color=color, lw=0.7, alpha=0.35)
        if not curves:
            continue
        made = True
        n = min(len(c[0]) for c in curves)          # seeds share the eval schedule; truncate to shortest
        ax.plot(curves[0][0][:n], np.mean([c[1][:n] for c in curves], 0), color=color, lw=2,
                label=f"{lab}, mean of {len(curves)} seeds")
    if not made:
        plt.close(fig)
        return print("skip m3_curves.png: no m3/{ppo,bcppo}_s*/log.jsonl with eval data")
    bc = [read_json(p) for p in sorted(glob.glob(os.path.join(root, "bc_s*", "test.json")))]
    bc = [t["success"] for t in bc if t]
    if bc:
        m, lo, hi = 100 * np.mean(bc), 100 * min(bc), 100 * max(bc)
        ax.axhspan(lo, hi, color="C2", alpha=0.15, lw=0)
        ax.axhline(m, color="C2", ls="--", label=f"BC test success, mean of {len(bc)} seeds (band = min-max)")
    ax.set_xscale("log")
    ax.set_xlabel("env steps (log scale)")
    ax.set_ylabel("validation success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Demos vs RL: success per env step")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, a.out, "m3_curves.png")


def fig_noise_cmp(a):
    rows = read_json(os.path.join(a.main, "cmp", "summary.json"))
    if not isinstance(rows, dict) or not rows:
        return print("skip noise_cmp.png: no cmp/summary.json with results")
    conds = [("clean", "clean"), ("noisy", "noisy"), ("clean-noisy", "clean -> noisy")]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.38
    for j, (method, color) in enumerate((("bc", "C0"), ("dagger", "C1"))):
        for i, (c, _) in enumerate(conds):
            r = rows.get(f"{c}/{method}")
            if not isinstance(r, dict) or not r.get("success"):
                continue
            x = i + (j - 0.5) * w
            ax.bar(x, 100 * r.get("mean", np.mean(r["success"])), w, color=color,
                   label=method.upper() if method == "bc" else "DAgger")
            ax.plot([x] * len(r["success"]), [100 * s for s in r["success"]], "k.", ms=5)
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend(keep.values(), keep.keys(), loc="lower left")
    ax.set_xticks(range(3), [c[1] for c in conds])
    ax.set_xlabel("training camera -> test camera (black dots = seeds)")
    ax.set_ylabel("test success (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Camera student: BC vs DAgger under camera noise")
    save(fig, a.out, "noise_cmp.png")


TEACHERS = [("dagger_m2_s0", "scripted, 8 mm switch"), ("dagger_m2_smooth_s0", "scripted, smooth approach"),
            ("dagger_m2_ppo_s0", "PPO network")]


def fig_teachers(a):
    """Randomized scenes: the same DAgger student trained from three teachers (seed 0; seed 1 as dots)."""
    runs = [(read_log(os.path.join(a.m4, d, "log.jsonl")), d, lab) for d, lab in TEACHERS]
    runs = [(r, d, lab) for r, d, lab in runs if any("eval_success" in x for x in r)]
    if not runs:
        return print("skip teachers.png: no dagger_m2_*/log.jsonl under --m4")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for k, (recs, d, lab) in enumerate(runs):
        recs = [r for r in recs if "eval_success" in r]
        ax1.plot([r["iter"] for r in recs], [100 * r["eval_success"] for r in recs], "o-", color=f"C{k}", label=lab)
    ax1.set_xlabel("DAgger iteration"); ax1.set_ylabel("validation success (%)"); ax1.set_ylim(-3, 103)
    ax1.set_title("Validation success per iteration (100 episodes)"); ax1.legend(loc="lower right")
    w = 0.38
    for k, (_, d, lab) in enumerate(runs):
        for j, (fname, cond) in enumerate((("test.json", "clean"), ("test_noisy.json", "noisy"))):
            r = read_json(os.path.join(a.m4, d, fname))
            if not r:
                continue
            x = k + (j - 0.5) * w
            ax2.bar(x, 100 * r["success"], w, color=f"C{k}", alpha=1.0 if cond == "clean" else 0.45,
                    yerr=yerr([r["success"]], [r["ci95"]]), capsize=3)
            ax2.text(x, 2, cond, ha="center", va="bottom", fontsize=8, rotation=90, color="white")
            r1 = read_json(os.path.join(a.m4, d.replace("_s0", "_s1"), fname))
            if r1:
                ax2.plot([x], [100 * r1["success"]], "k.", ms=8)
    ax2.set_xticks(range(len(runs)), [lab for _, _, lab in runs], fontsize=8)
    ax2.set_ylabel("test success (%), 500 episodes"); ax2.set_ylim(0, 105)
    ax2.set_title("Test: clean vs noisy camera (dots = seed 1)")
    save(fig, a.out, "teachers.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="runs")
    ap.add_argument("--m2", default="runs")
    ap.add_argument("--m3", default="runs")
    ap.add_argument("--m4", default="runs", help="runs of the M4 teacher comparison")
    ap.add_argument("--out", default="docs/fig")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (fig_bc_demos, fig_dagger_iters, fig_reward_hacking, fig_finetune_lr, fig_stiffness,
              fig_m3_curves, fig_noise_cmp, fig_teachers):
        f(a)


if __name__ == "__main__":
    main()
