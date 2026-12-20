"""Run many GraspBatch simulators in parallel worker processes (CPU only), as in the Go1 project."""
import multiprocessing as mp
import os

import numpy as np


def _worker(conn, n_envs, seed, cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    from grasp.env import GraspBatch
    env = GraspBatch(n_envs, seed=seed, cfg=cfg)
    conn.send(env.obs.copy())
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            conn.send(env.step(arg))
        elif cmd == "close":
            conn.close()
            return


class SubprocVec:
    def __init__(self, n_workers, envs_per_worker, seed=0, cfg=None):
        ctx = mp.get_context("spawn")
        self.k = envs_per_worker
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, envs_per_worker, seed * 1000 + w, cfg), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.obs = np.concatenate([c.recv() for c in self.conns])
        self.n = len(self.obs)

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.k:(w + 1) * self.k]))
        outs = [c.recv() for c in self.conns]
        obs = np.concatenate([o[0] for o in outs])
        rew = np.concatenate([o[1] for o in outs])
        done = np.concatenate([o[2] for o in outs])
        tout = np.concatenate([o[3] for o in outs])
        infos = [i for o in outs for i in o[4]]
        return obs, rew, done, tout, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
