"""M1: train the state-based (privileged) grasp policy with PPO. CPU only, resumable.

Example (be gentle with other jobs on the machine):
    nice -n 10 uv run python -m scripts.train_ppo --run runs/ppo_s0 --seed 0 --total-steps 20e6
"""
import argparse
import json
import os
import signal
import time

os.environ["OMP_NUM_THREADS"] = "1"   # inherited by the env workers

import numpy as np
import torch

from grasp.bc import bc_loss, load_demos
from grasp.env import dims
from grasp.evaluate import VAL_SEED, evaluate
from grasp.ppo import PPO, ActorCritic
from grasp.vec_env import SubprocVec


def save(path, net, ppo, it, steps, best, freeze_norm=False):
    tmp = path + ".tmp"
    torch.save(dict(net=net.state_dict(), opt=ppo.opt.state_dict(), lr=ppo.lr, it=it, steps=steps,
                    best=best, freeze_norm=freeze_norm), tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo_s0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs-per-worker", type=int, default=16)
    ap.add_argument("--steps-per-env", type=int, default=32)
    ap.add_argument("--total-steps", type=float, default=20e6)
    ap.add_argument("--max-iters", type=int, default=0, help="stop after N iterations this session (smoke tests)")
    ap.add_argument("--eval-every", type=int, default=25, help="iterations between fixed-seed evaluations")
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2, help="torch threads for the learner")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-std", type=float, default=0.6)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cfg", default="{}", help="env config overrides as JSON")
    ap.add_argument("--init", default="", help="start from this checkpoint's policy (e.g. a BC run's bc.pt)")
    ap.add_argument("--finetune-std", type=float, default=0.1,
                    help="exploration std when starting from --init; larger noise wrecks a cloned policy")
    ap.add_argument("--bc-coef", type=float, default=0.0,
                    help="weight of a BC loss on demos added to PPO (DAPG-style); fades to 0")
    ap.add_argument("--bc-decay-iters", type=int, default=200, help="iterations over which --bc-coef fades")
    ap.add_argument("--demos", default="demos/demos_400.npz")
    ap.add_argument("--n-demos", type=int, default=200)
    ap.add_argument("--continue-success", action="store_true",
                    help="training envs keep going after success (evaluation unchanged)")
    ap.add_argument("--min-lr", type=float, default=1e-5,
                    help="floor of the KL-adaptive learning rate; fine-tuning at small std needs lower")
    ap.add_argument("--finetune-lr", type=float, default=0.0,
                    help="with --init: learning rate when the actor starts training (0 = keep --lr)")
    ap.add_argument("--critic-warmup", type=int, default=0,
                    help="iterations that train only the critic (use with --init)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.run, exist_ok=True)
    ckpt, best_path = os.path.join(a.run, "latest.pt"), os.path.join(a.run, "best.pt")
    logf = open(os.path.join(a.run, "log.jsonl"), "a")
    with open(os.path.join(a.run, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    cfg = json.loads(a.cfg)
    OBS_DIM, N_ACT = dims(cfg)                      # 34 and 5 with the wrist

    net = ActorCritic(OBS_DIM, N_ACT, init_std=a.init_std)
    ppo = PPO(net, lr=a.lr, ent=a.ent, min_lr=a.min_lr)
    it, steps, best = 0, 0, -1.0
    # A policy trained with a fixed normaliser (BC) breaks if its input scaling moves under it.
    freeze_norm = bool(a.init)
    if os.path.exists(ckpt):
        s = torch.load(ckpt, weights_only=False)
        net.load_state_dict(s["net"]); ppo.opt.load_state_dict(s["opt"])
        ppo.lr, it, steps, best = s["lr"], s["it"], s["steps"], s["best"]
        freeze_norm = s.get("freeze_norm", False)
        print(f"resumed it={it} steps={steps:,} best_eval={best:.3f}", flush=True)
    elif a.init:
        s = torch.load(a.init, weights_only=False)
        net.load_state_dict(s["net"])            # actor + normaliser; critic is untrained
        with torch.no_grad():
            net.log_std.fill_(float(np.log(a.finetune_std)))
        print(f"initialised from {a.init} (demo env steps: {s.get('env_steps', 0):,})", flush=True)
    # A policy trained with a fixed normaliser (BC) breaks if its input scaling moves under it.
    demo_steps = int(torch.load(a.init, weights_only=False).get("env_steps", 0)) if a.init else 0

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    aux = None
    if a.bc_coef > 0:
        d_obs, d_act, *_ = load_demos(a.demos, a.n_demos)
        d_obs, d_act = torch.from_numpy(d_obs), torch.from_numpy(np.clip(d_act, -1, 1))

        def aux():
            b = torch.randint(0, len(d_obs), (256,))
            return bc_loss(net.act_mean(d_obs[b]), d_act[b])

    venv = SubprocVec(a.workers, a.envs_per_worker, seed=a.seed * 7919 + it, cfg=cfg | {"desync": True, "continue_success": a.continue_success})
    N, T = venv.n, a.steps_per_env
    obs = torch.from_numpy(venv.obs)
    ep_ret, ep_len = np.zeros(N), np.zeros(N, int)
    recent = []                                             # last 200 finished training episodes
    session = 0
    print(f"envs={N} batch={N * T} workers={a.workers}", flush=True)
    try:
        while steps < a.total_steps and not stop["flag"]:
            t0 = time.time()
            B_obs = torch.zeros(T, N, OBS_DIM); B_act = torch.zeros(T, N, N_ACT)
            B_logp = torch.zeros(T, N); B_val = torch.zeros(T, N)
            B_rew = torch.zeros(T, N); B_done = torch.zeros(T, N)
            finished = []                                   # (return, length, success, lost, grasped)
            with torch.no_grad():
                for t in range(T):
                    d = net.dist(obs)
                    act = d.sample()
                    B_obs[t], B_act[t] = obs, act
                    B_logp[t], B_val[t] = d.log_prob(act).sum(-1), net.value(obs)
                    o, r, dn, to, inf = venv.step(act.numpy())
                    ep_ret += r; ep_len += 1
                    # time-limit ends are not real ends: bootstrap with the value estimate
                    r = torch.from_numpy(r) + ppo.gamma * B_val[t] * torch.from_numpy(to).float()
                    B_rew[t], B_done[t] = r, torch.from_numpy(dn).float()
                    for i in np.flatnonzero(dn):
                        finished.append((ep_ret[i], ep_len[i], inf[i]["success"], inf[i]["lost"]))
                        ep_ret[i] = 0; ep_len[i] = 0
                    obs = torch.from_numpy(o)
                last_val = net.value(obs)
            t_coll = time.time() - t0
            fade = max(0.0, 1 - max(0, it - a.critic_warmup) / a.bc_decay_iters)
            if a.init and a.finetune_lr and it == a.critic_warmup:
                # The critic warmed up at --lr; a cloned actor's first steps at that rate undo the cloning
                # before the KL-adaptive rate can come down.
                ppo.lr = a.finetune_lr
                for g in ppo.opt.param_groups:
                    g["lr"] = ppo.lr
            st = ppo.update(B_obs, B_act, B_logp, B_val, B_rew, B_done, last_val,
                            train_actor=it >= a.critic_warmup, aux=aux, aux_coef=a.bc_coef * fade)
            # Update the normaliser only after the PPO step: changing it between acting and learning
            # changes the network's inputs, which looks like a big policy change (KL spike) and
            # makes the adaptive learning rate collapse.
            if not freeze_norm:
                net.norm.update(B_obs)
            it += 1; session += 1; steps += N * T
            dt = time.time() - t0

            rec = dict(it=it, steps=steps, demo_env_steps=demo_steps, fps=N * T / dt, coll_s=t_coll, upd_s=dt - t_coll,
                       rew_per_step=B_rew.mean().item(), std=net.log_std.exp().mean().item(),
                       time=time.time(), **st)
            recent = (recent + finished)[-200:]
            if recent:
                f = np.array(recent, dtype=float)
                rec.update(episodes=len(f), ep_return=f[:, 0].mean(), ep_len=f[:, 1].mean(),
                           train_success=f[:, 2].mean(), lost=f[:, 3].mean())
            if it % a.eval_every == 0:
                ev = evaluate(net, n_env=50, per_env=max(1, a.eval_episodes // 50), seed=VAL_SEED, cfg=cfg)
                rec.update({f"eval_{k}": v for k, v in ev.items()})
                if ev["success"] > best:
                    best = ev["success"]
                    save(best_path, net, ppo, it, steps, best, freeze_norm)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if it % 10 == 0 or session <= 3 or "eval_success" in rec:
                ev = f" | eval {rec['eval_success']:.1%} [{rec['eval_ci95'][0]:.0%}-{rec['eval_ci95'][1]:.0%}]" \
                    if "eval_success" in rec else ""
                print(f"it {it:5d} steps {steps / 1e6:6.2f}M fps {rec['fps']:6.0f} "
                      f"ret {rec.get('ep_return', float('nan')):6.2f} len {rec.get('ep_len', float('nan')):5.1f} "
                      f"succ {rec.get('train_success', float('nan')):.2f} std {rec['std']:.2f} "
                      f"kl {st['kl']:.4f} lr {ppo.lr:.1e}{ev}", flush=True)
            if it % 10 == 0:
                save(ckpt, net, ppo, it, steps, best, freeze_norm)
            if a.max_iters and session >= a.max_iters:
                break
    finally:
        save(ckpt, net, ppo, it, steps, best, freeze_norm)
        venv.close()
        print(f"saved it={it} steps={steps:,} best_eval={best:.3f}", flush=True)


if __name__ == "__main__":
    main()
