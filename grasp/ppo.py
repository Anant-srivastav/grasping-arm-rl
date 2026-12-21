"""Actor-critic, observation normaliser and PPO (PyTorch, CPU). The PPO update follows the Go1 project's:
GAE, clipped policy and value losses, KL-adaptive learning rate, action std capped at 1."""
import torch
import torch.nn as nn


def mlp(inp, hidden, out):
    layers, a = [], inp
    for h in hidden:
        layers += [nn.Linear(a, h), nn.ELU()]
        a = h
    layers.append(nn.Linear(a, out))
    return nn.Sequential(*layers)


class ObsNorm(nn.Module):
    """Running mean and variance of observations (parallel Welford). Saved with the policy, so
    evaluation uses the same scaling as training. Frozen unless update() is called."""

    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256), init_std=0.6):
        super().__init__()
        self.norm = ObsNorm(obs_dim)
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_std)).log())
        nn.init.zeros_(self.actor[-1].bias)
        self.actor[-1].weight.data.mul_(0.01)        # start with near-zero mean actions

    @classmethod
    def load(cls, path):
        """A saved policy with its own observation and action sizes (wrist policies are larger)."""
        import torch as _t
        sd = _t.load(path, weights_only=False)["net"]
        net = cls(sd["norm.mean"].shape[0], sd["log_std"].shape[0])
        net.load_state_dict(sd)
        return net

    def act_mean(self, obs):
        return self.actor(self.norm(obs))

    def dist(self, obs):
        mean = self.act_mean(obs)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, obs):
        return self.critic(self.norm(obs)).squeeze(-1)


class PPO:
    def __init__(self, net, lr=3e-4, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                 ent=0.0, vcoef=1.0, max_grad=1.0, desired_kl=0.01, min_lr=1e-5):
        self.net, self.lr = net, lr
        self.opt = torch.optim.Adam([p for n, p in net.named_parameters()], lr=lr)
        self.epochs, self.mb, self.clip = epochs, minibatches, clip
        self.gamma, self.lam, self.ent, self.vcoef = gamma, lam, ent, vcoef
        self.max_grad, self.desired_kl, self.min_lr = max_grad, desired_kl, min_lr

    def advantages(self, rew, val, done, last_val):
        """GAE over tensors shaped [T, N]. done marks the step after which the episode ended."""
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        gae = torch.zeros_like(last_val)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * nv * nonterm - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv

    def update(self, obs, act, logp, val, rew, done, last_val, train_actor=True, aux=None, aux_coef=0.0):
        """Tensors shaped [T, N, ...]. Returns a stats dict. train_actor=False trains only the
        critic (warm-up before fine-tuning a behavior-cloned actor). aux() returns an extra actor
        loss (e.g. BC on demos, as in DAPG) added with weight aux_coef."""
        adv = self.advantages(rew, val, done, last_val)
        ret = adv + val
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        obs, act, logp, val, adv, ret = map(flat, (obs, act, logp, val, adv, ret))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        B = obs.shape[0]
        mbs = B // self.mb
        stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, kl=0.0, clip_frac=0.0)
        n = 0
        for _ in range(self.epochs):
            perm = torch.randperm(B)
            for k in range(self.mb):
                idx = perm[k * mbs:(k + 1) * mbs]
                d = self.net.dist(obs[idx])
                new_logp = d.log_prob(act[idx]).sum(-1)
                ratio = (new_logp - logp[idx]).exp()
                with torch.no_grad():
                    kl = (logp[idx] - new_logp).mean().abs()
                    if self.desired_kl and train_actor:
                        if kl > 2 * self.desired_kl:
                            self.lr = max(self.min_lr, self.lr / 1.5)
                        elif kl < self.desired_kl / 2:
                            self.lr = min(1e-2, self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr
                pi = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                v = self.net.value(obs[idx])
                v_clip = val[idx] + (v - val[idx]).clamp(-self.clip, self.clip)
                vl = torch.max((v - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2).mean()
                entropy = d.entropy().sum(-1).mean()
                loss = (pi - self.ent * entropy if train_actor else 0.0) + self.vcoef * vl
                if train_actor and aux is not None and aux_coef > 0:
                    loss = loss + aux_coef * aux()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():
                    self.net.log_std.clamp_(max=0.0)  # cap action std at 1 so exploration can't run away
                stats["pi_loss"] += pi.item(); stats["v_loss"] += vl.item()
                stats["entropy"] += entropy.item(); stats["kl"] += kl.item()
                stats["clip_frac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                n += 1
        return {k: v / n for k, v in stats.items()} | {"lr": self.lr}
