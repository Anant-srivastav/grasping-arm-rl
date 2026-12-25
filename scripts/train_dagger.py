"""M4: distil the privileged teacher into a camera student with DAgger (Ross et al., 2011).

Iteration 0 runs the teacher and clones it (plain BC). Each later iteration lets the student drive
(the teacher drives each step with probability beta = beta0 * decay^k), labels every visited state
with the teacher's action, adds it to the dataset, and retrains the student on everything so far.
That fixes BC's weakness: the student learns what to do in the states its own mistakes lead to.

    nice -n 10 uv run python -m scripts.train_dagger --run runs/dagger_s0 --iters 8
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from grasp.bc import bc_loss
from grasp.camera import RGBDCamera
from grasp.env import GraspBatch, dims, proprio_idx
from grasp.evaluate import VAL_SEED, evaluate
from grasp.expert import expert_action
from grasp.ppo import ActorCritic
from grasp.student import Student


def scripted_teacher(env):
    return np.array([expert_action(env, i) for i in range(env.n)])


def ppo_teacher(path):
    """A trained state policy (e.g. the M2 PPO teacher) as the teacher: its mean action, clipped."""
    net = ActorCritic.load(path)
    net.eval()

    @torch.no_grad()
    def teacher(env):
        return net.act_mean(torch.from_numpy(env.obs)).clamp(-1, 1).numpy()
    return teacher


class StudentPolicy:
    """Runs the student inside an env: renders each copy's camera, returns actions."""

    def __init__(self, net, model, noise=None, seed=0):
        """noise: dict(depth=metres, dropout=fraction, rgb=0-255 units), or None for a clean camera.
        noise["mix"] < 1: only that fraction of the env copies (the first ones) get the noisy
        camera, the rest a clean one, so the data holds both kinds of image."""
        n = noise or {}
        self.net = net
        self.mix = n.get("mix", 1.0)
        self.cam = RGBDCamera(model, noise=n.get("depth", 0.0), dropout=n.get("dropout", 0.0),
                              rgb_noise=n.get("rgb", 0.0), seed=seed)
        self.clean_cam = RGBDCamera(model, seed=seed) if self.mix < 1 else None

    def camera_for(self, i, n):
        return self.cam if self.clean_cam is None or (i + 0.5) / n < self.mix else self.clean_cam

    def images(self, env):
        n = len(env.data)
        return np.stack([self.camera_for(i, n)(d, env.models[i]) for i, d in enumerate(env.data)])

    def close(self):
        self.cam.close()
        if self.clean_cam is not None:
            self.clean_cam.close()

    @torch.no_grad()
    def __call__(self, obs, env, img=None):
        img = self.images(env) if img is None else img
        idx = env.proprio_idx
        prop = obs[:, idx] if torch.is_tensor(obs) else torch.from_numpy(obs[:, idx])
        return self.net(torch.from_numpy(img), prop).numpy()


def rollout(env, policy, beta, n_episodes, rng, teacher_fn=scripted_teacher):
    """Collect (image, proprio, teacher action) until n_episodes finish. Returns data and stats."""
    imgs, props, acts = [], [], []
    done_eps = wins = 0
    while done_eps < n_episodes:
        img = policy.images(env)
        teacher = teacher_fn(env)
        student = policy(env.obs, env, img)
        use_teacher = rng.random(env.n) < beta
        act = np.where(use_teacher[:, None], teacher, student)
        imgs.append(img); props.append(env.obs[:, env.proprio_idx].copy()); acts.append(teacher)
        _, _, done, _, infos = env.step(act)
        for i in np.flatnonzero(done):
            done_eps += 1; wins += infos[i]["success"]
    return (np.concatenate(imgs), np.concatenate(props), np.concatenate(acts).astype(np.float32),
            wins / done_eps)


def fit(net, I, P, A, epochs, batch=256, lr=1e-3, log=print, device="cpu"):
    """Supervised training on the whole aggregated dataset (warm-started from the last iteration).
    Only this step can use a GPU; the network is back on the CPU when it returns."""
    I, P, A = torch.from_numpy(I), torch.from_numpy(P), torch.from_numpy(np.clip(A, -1, 1))
    net.norm.mean.zero_(); net.norm.var.fill_(1.0); net.norm.count.fill_(1e-4)
    net.norm.update(P)                                   # refit the input scaling on all data so far
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(len(I))
        tot = n = 0
        for k in range(0, len(perm), batch):
            b = perm[k:k + batch]
            loss = bc_loss(net(I[b].to(device), P[b].to(device)), A[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
    net.to("cpu")
    log(f"  fit: {len(I):,} samples, {epochs} epochs, final train loss {tot / n:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/dagger_s0")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--eps-first", type=int, default=150,
                    help="teacher episodes in iteration 0; a 3-iteration test with 24 per iteration "
                         "gave 0%%, 160 teacher episodes alone gave 98%%")
    ap.add_argument("--eps-per-iter", type=int, default=50)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--beta-decay", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-episodes", type=int, default=100, help="per iteration; the final eval uses 500")
    ap.add_argument("--final-episodes", type=int, default=500)
    ap.add_argument("--depth-noise", type=float, default=0.0, help="metres of Gaussian depth noise")
    ap.add_argument("--dropout", type=float, default=0.0, help="fraction of dead depth pixels")
    ap.add_argument("--rgb-noise", type=float, default=0.0, help="Gaussian RGB pixel noise (0-255 units)")
    ap.add_argument("--noise-mix", type=float, default=1.0,
                    help="fraction of env copies that use the noisy camera (the rest clean); 1 = all")
    ap.add_argument("--eval-noise", default="",
                    help='test-time camera noise as JSON, e.g. \'{"depth": 0.01, "dropout": 0.05, "rgb": 8}\'; '
                         "default: same as training")
    ap.add_argument("--method", default="", help="label for results; default: 'bc' if beta never decays, else 'dagger'")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="where the network is fitted: cpu or mps (Mac GPU)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default="scripted",
                    help="'scripted' (grasp/expert.py) or a PPO checkpoint such as runs/ppo_m2_cs_s0/best.pt")
    ap.add_argument("--cfg", default="", help='environment config as JSON, e.g. \'{"rand": true, "expert_lift": 0.25}\' (M2)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train_noise = dict(depth=a.depth_noise, dropout=a.dropout, rgb=a.rgb_noise)
    if a.noise_mix < 1:
        train_noise["mix"] = a.noise_mix
    eval_noise = json.loads(a.eval_noise) if a.eval_noise else train_noise
    cfg = json.loads(a.cfg) if a.cfg else None
    method = a.method or ("bc" if a.beta0 == 1.0 and a.beta_decay == 1.0 else "dagger")
    rng = np.random.default_rng(a.seed)
    teacher_fn = scripted_teacher if a.teacher == "scripted" else ppo_teacher(a.teacher)
    os.makedirs(a.run, exist_ok=True)
    with open(os.path.join(a.run, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    logf = open(os.path.join(a.run, "log.jsonl"), "a")

    net = Student(n_act=dims(cfg)[1], n_proprio=len(proprio_idx(cfg)))
    data = None
    best = -1.0
    for k in range(a.iters):
        t0 = time.time()
        beta = a.beta0 * a.beta_decay ** k
        env = GraspBatch(a.n_env, seed=10_000 * (a.seed + 1) + k, cfg=cfg)   # never the test seed
        pol = StudentPolicy(net, env.m, train_noise, seed=k)
        I, P, A, roll_succ = rollout(env, pol, beta, a.eps_first if k == 0 else a.eps_per_iter, rng,
                                    teacher_fn)
        pol.close()
        data = (I, P, A) if data is None else tuple(np.concatenate([x, y]) for x, y in zip(data, (I, P, A)))
        print(f"iter {k}: beta {beta:.3f}, rollout success {roll_succ:.0%}, +{len(I):,} samples", flush=True)
        fit(net, *data, epochs=a.epochs, device=a.device)
        net.eval()
        epol = StudentPolicy(net, GraspBatch(1).m, eval_noise, seed=99)
        # validation episodes, not the test set: the best iteration is chosen with these
        ev = evaluate(epol, n_env=50, per_env=max(1, a.eval_episodes // 50), seed=VAL_SEED, cfg=cfg,
                      pass_env=True)
        epol.close()
        net.train()
        rec = dict(iter=k, beta=beta, rollout_success=roll_succ, samples=len(data[0]),
                   seconds=time.time() - t0, **{f"eval_{x}": y for x, y in ev.items()})
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"  eval: {ev['success']:.1%} [{ev['ci95'][0]:.0%}-{ev['ci95'][1]:.0%}] over {ev['episodes']} "
              f"episodes ({time.time() - t0:.0f} s this iteration)", flush=True)
        torch.save(dict(net=net.state_dict(), iter=k), os.path.join(a.run, "latest.pt"))
        if ev["success"] > best:
            best = ev["success"]
            torch.save(dict(net=net.state_dict(), iter=k), os.path.join(a.run, "best.pt"))

    if a.final_episodes:
        net.load_state_dict(torch.load(os.path.join(a.run, "best.pt"))["net"]); net.eval()
        epol = StudentPolicy(net, GraspBatch(1).m, eval_noise, seed=123)
        ev = evaluate(epol, n_env=50, per_env=a.final_episodes // 50, cfg=cfg, pass_env=True)
        ev.update(method=method, seed=a.seed, cfg=cfg, train_noise=train_noise, eval_noise=eval_noise,
                  samples=len(data[0]), iters=a.iters, teacher=a.teacher)
        with open(os.path.join(a.run, "test.json"), "w") as f:
            json.dump(ev, f, indent=1)
        print(f"FINAL (best iteration): {ev['success']:.1%} (95% CI {ev['ci95'][0]:.1%}-{ev['ci95'][1]:.1%}) "
              f"over {ev['episodes']} episodes", flush=True)


if __name__ == "__main__":
    main()
