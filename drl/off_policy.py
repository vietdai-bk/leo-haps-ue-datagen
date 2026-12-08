"""DDPG and SAC adapted to the discrete actions A and X (baselines).

The critic takes one-hot actions; the actor gets its gradient through the straight-through (Gumbel-)softmax.
DDPG: deterministic target and actor (arg max), one critic, sampling only for exploration.
SAC: sampled actions, twin critics, entropy bonus with a learned temperature.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from drl.policies import Critic, entropy

OBS = ('leo', 'ue', 'glob', 'share')


def one_hot(logp, sample):
    """Hard one-hot action with the gradient of the softmax."""
    if sample:
        return F.gumbel_softmax(logp.clamp(min=-1e8), hard=True)
    soft = logp.exp()
    return F.one_hot(logp.argmax(-1), logp.shape[-1]) + soft - soft.detach()


class OffPolicy:
    def __init__(self, policy, args):
        self.policy, self.args, self.sac = policy, args, args.algo == 'sac'
        self.critics = torch.nn.ModuleList([Critic() for _ in range(2 if self.sac else 1)])
        self.target_critics, self.target_policy = copy.deepcopy(self.critics), copy.deepcopy(policy)
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float32, requires_grad=True)
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=args.lr)
        self.opt_q = torch.optim.Adam(self.critics.parameters(), lr=args.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=args.lr)
        self.buf, self.n, self.size = None, 0, args.buffer

    def add(self, batch):
        m = len(batch['a'])
        if self.buf is None:
            self.buf = {k: np.empty((self.size, *v.shape[1:]), v.dtype) for k, v in batch.items()}
        idx = (self.n + np.arange(m)) % self.size
        for k, v in batch.items():
            self.buf[k][idx] = v
        self.n += m

    def q(self, critics, b, a, x):
        return torch.stack([c(b, a, x) for c in critics])

    def update(self, batch):
        self.add({k: v.astype(np.float16) if k.endswith('share') else v for k, v in batch.items()})
        args, rng = self.args, np.random.default_rng(self.n)
        stats = []
        for _ in range(args.updates):
            idx = rng.integers(min(self.n, self.size), size=args.minibatch)
            b = {k: torch.as_tensor(v[idx]) for k, v in self.buf.items()}
            b = {k: v.float() if v.dtype == torch.float16 else v for k, v in b.items()}
            nxt = {k: b['next_' + k] for k in OBS}
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                la, lx, _ = (self.policy if self.sac else self.target_policy).independent(nxt)
                v = self.q(self.target_critics, nxt, one_hot(la, self.sac), one_hot(lx, self.sac)).min(0).values
                if self.sac:
                    v = v + alpha * (entropy(la) + entropy(lx).sum(1))
                y = b['r'] + args.gamma * (1 - b['done']) * v
            a = F.one_hot(b['a'], la.shape[-1]).float()
            loss_q = (self.q(self.critics, b, a, F.one_hot(b['x'], 3).float()) - y).square().mean()
            self.opt_q.zero_grad()
            loss_q.backward()
            self.opt_q.step()

            la, lx, _ = self.policy.independent(b)
            ent = entropy(la) + entropy(lx).sum(1)
            loss_pi = -self.q(self.critics, b, one_hot(la, self.sac), one_hot(lx, self.sac)).min(0).values.mean()
            if self.sac:
                loss_pi = loss_pi - alpha * ent.mean()
                target = 0.1 * (np.log(la.shape[-1] - 1) + lx.shape[1] * np.log(2))       # 10 % of the maximum entropy
                loss_alpha = self.log_alpha.exp() * (ent.mean().detach() - target)
                self.opt_alpha.zero_grad()
                loss_alpha.backward()
                self.opt_alpha.step()
            self.opt_pi.zero_grad()
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.opt_pi.step()
            with torch.no_grad():
                for net, tgt in ((self.critics, self.target_critics), (self.policy, self.target_policy)):
                    for p, q in zip(net.parameters(), tgt.parameters()):
                        q.lerp_(p, 0.005)
            stats.append((loss_q.item(), ent.mean().item()))
        return dict(zip(('loss_q', 'entropy'), np.mean(stats, axis=0).tolist()))
