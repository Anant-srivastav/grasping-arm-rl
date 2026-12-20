"""Behavior cloning from scripted demos (M3).

Trains the same ActorCritic that PPO uses (only the actor mean and the observation normaliser),
so the result is evaluated with the same code and can be fine-tuned by PPO (train_ppo --init).

    uv run python -m scripts.train_bc --demos demos/demos_400.npz --n-demos 100 --run runs/bc_100_s0
"""
import argparse
import json
import os

import numpy as np
import torch

from grasp.env import N_ACT, OBS_DIM
from grasp.evaluate import evaluate
from grasp.bc import bc_loss, load_demos
from grasp.ppo import ActorCritic


def train_bc(obs, act, starts, lens, seed=0, epochs=300, batch=512, lr=1e-3, val_frac=0.1,
             init_std=0.3, patience=40, log=print):
    """Episode-level train/validation split; keeps the epoch with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ep = rng.permutation(len(starts))
    n_val = max(1, int(round(val_frac * len(ep))))
    idx = lambda eps: np.concatenate([np.arange(starts[e], starts[e] + lens[e]) for e in eps])
    tr, va = idx(ep[n_val:]), idx(ep[:n_val])
    O, A = torch.from_numpy(obs), torch.from_numpy(np.clip(act, -1, 1))

    net = ActorCritic(OBS_DIM, N_ACT, init_std=init_std)
    net.norm.update(O[tr])                         # fit the normaliser on training demos only
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        perm = torch.from_numpy(rng.permutation(tr))
        for k in range(0, len(perm), batch):
            b = perm[k:k + batch]
            loss = bc_loss(net.act_mean(O[b]), A[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            val = bc_loss(net.act_mean(O[va]), A[va]).item()
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if epoch % 25 == 0:
            log(f"epoch {epoch:4d} train {loss.item():.4f} val {val:.4f}")
        if bad >= patience:
            log(f"early stop at epoch {epoch}; best val {best:.4f}")
            break
    net.load_state_dict(best_state)
    return net, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="demos/demos_400.npz")
    ap.add_argument("--n-demos", type=int, default=400, help="use the first N demos (nested subsets)")
    ap.add_argument("--run", default="runs/bc_400_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    obs, act, starts, lens, env_steps = load_demos(a.demos, a.n_demos)
    print(f"{len(starts)} demos, {len(obs)} transitions, {env_steps:,} env steps to collect")
    net, val = train_bc(obs, act, starts, lens, seed=a.seed, epochs=a.epochs)
    os.makedirs(a.run, exist_ok=True)
    torch.save(dict(net=net.state_dict(), bc_val_loss=val, n_demos=len(starts), env_steps=env_steps),
               os.path.join(a.run, "bc.pt"))
    net.eval()
    res = evaluate(net, n_env=50, per_env=max(1, a.eval_episodes // 50))
    res.update(method="bc", n_demos=len(starts), transitions=len(obs), env_steps=env_steps,
               seed=a.seed, bc_val_loss=val)
    with open(os.path.join(a.run, "test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"BC ({len(starts)} demos, seed {a.seed}): success {res['success']:.1%} "
          f"(95% CI {res['ci95'][0]:.1%}-{res['ci95'][1]:.1%}); lost {res['lost']:.1%}, "
          f"timeout {res['timeout']:.1%}")


if __name__ == "__main__":
    main()
