"""Networks of the four algorithms. All use the same state and encoders; they differ in how A and X are chosen:

  am_ppo           pi(A | s) * prod_u pi(x_u | s, A, x_1 .. x_{u-1}), resource-aware masks (proposed)
  ppo, ddpg, sac   pi(A | s) * prod_u pi(x_u | s): independent choices without masks; an infeasible one gives no service
  ppo_mask         ablation: ppo with the masks of am_ppo
  ar_ppo           ablation: am_ppo without masks

For am_ppo and ar_ppo the UEs assigned so far enter through the remaining backhaul and LEO time and the beam overlap with the UEs
already on the HAPS (Env.ue), so PPO updates need no recurrence.
"""
import numpy as np
import torch
from torch import nn

from drl.env import N_GLOBAL, N_LEO, N_STATIC, N_UE

ALGOS = {'am_ppo': 'AM-PPO-SCA', 'ppo': 'PPO-SCA', 'ddpg': 'DDPG-SCA', 'sac': 'SAC-SCA',
         'ppo_mask': 'PPO-SCA with masks', 'ar_ppo': 'AM-PPO-SCA without masks'}


def mlp(*n):
    layers = []
    for i in range(len(n) - 1):
        layers += [nn.Linear(n[i], n[i + 1])] + ([nn.Tanh()] if i < len(n) - 2 else [])
    return nn.Sequential(*layers)


def masked(logits, mask):
    return torch.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)


def entropy(logp):
    return -(logp.exp() * logp.clamp(min=-1e8)).sum(-1)


class Policy(nn.Module):
    """Shared per-LEO and per-UE networks: no dependence on the order of the satellites, which changes per episode."""

    def __init__(self, algo='am_ppo', d=64):
        super().__init__()
        self.conditioned, self.masks = algo in ('am_ppo', 'ar_ppo'), algo in ('am_ppo', 'ppo_mask')
        self.leo_enc, self.ue_enc = mlp(N_LEO, d, d), mlp(N_STATIC, d, d)
        self.ctx = mlp(2 * d + N_GLOBAL, d, d)
        self.leo_head = mlp(2 * d, d, 1)
        self.ue_head = mlp(N_UE + 2 * d if self.conditioned else N_STATIC + d, d, d, 3)
        self.value = mlp(d, d, 1)
        for head in (self.leo_head, self.ue_head):            # start close to uniform over the allowed actions
            nn.init.zeros_(head[-1].bias)
            head[-1].weight.data *= 0.01
        self.none = nn.Parameter(torch.zeros(1))              # score of "no LEO" (am_ppo: only when none is available)

    def encode(self, leo, ue, glob):
        e = self.leo_enc(leo)
        ctx = torch.tanh(self.ctx(torch.cat([e.mean(-2), self.ue_enc(ue).mean(-2), glob], -1)))
        return e, ctx

    def leo_logits(self, e, ctx):
        s = self.leo_head(torch.cat([e, ctx.unsqueeze(-2).expand_as(e)], -1)).squeeze(-1)
        return torch.cat([self.none.expand(*s.shape[:-1], 1), s], -1)

    def chosen(self, e, a):
        pad = torch.cat([torch.zeros_like(e[..., :1, :]), e], -2)
        return torch.gather(pad, -2, a[..., None, None].expand(*a.shape, 1, e.shape[-1])).squeeze(-2)

    def independent(self, b):
        """Log-probabilities of A [B, S+1] and of every x_u [B, U, 3] given only the state, and ctx."""
        e, ctx = self.encode(b['leo'], b['ue'], b['glob'])
        some = torch.arange(e.shape[-2] + 1) > 0              # always a LEO and a node
        la = masked(self.leo_logits(e, ctx), some)
        z = ctx.unsqueeze(-2).expand(*b['ue'].shape[:-1], ctx.shape[-1])
        return la, masked(self.ue_head(torch.cat([b['ue'], z], -1)), torch.tensor([False, True, True])), ctx

    def _heads(self, b):
        """Log-probabilities of A and of every x_u for stored transitions, and ctx."""
        if not (self.conditioned or self.masks):
            return self.independent(b)
        e, ctx = self.encode(b['leo'], b['ue'], b['glob'])
        la = masked(self.leo_logits(e, ctx), b['mask'])
        uf, z = b['uf'], ctx
        if self.conditioned:
            z = torch.cat([self.chosen(e, b['a']), ctx], -1)
        else:
            uf = uf[..., :N_STATIC]
        return la, masked(self.ue_head(torch.cat([uf, z.unsqueeze(1).expand(-1, uf.shape[1], -1)], -1)), b['um']), ctx

    def evaluate(self, b):
        """Log-probability of each decision [B, 1+U] (A, then the UEs), joint entropy and state value."""
        la, lx, ctx = self._heads(b)
        logp = torch.cat([la.gather(1, b['a'][:, None]), lx.gather(2, b['x'][..., None]).squeeze(2)], 1)
        return logp, entropy(la) + entropy(lx).sum(1), self.value(ctx).squeeze(-1)

    @torch.no_grad()
    def act(self, env, obs, greedy=False, follow=None):
        """Choose A and X for the current slot and set them in env; returns the transition.
        follow = (a, nodes in priority order): take this action instead (imitation of a rule)."""
        pick = (lambda lp: lp.argmax(-1)) if greedy else (lambda lp: torch.distributions.Categorical(logits=lp).sample())
        t = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
        if not (self.conditioned or self.masks):
            la, lx, ctx = self.independent(t)
            a, x = (pick(la[0]), pick(lx[0])) if follow is None else map(torch.as_tensor, follow)
            env.apply(int(a), x.numpy())
            logp = torch.cat([la[0, a][None], lx[0].gather(1, x[:, None]).squeeze(1)])
            return dict(obs, a=int(a), x=x.numpy(), logp=logp.numpy(), v=float(self.value(ctx)))
        if not self.masks:                                    # always a LEO and a node, feasible or not
            obs = dict(obs, mask=np.arange(len(obs['mask'])) > 0)
            t['mask'] = torch.as_tensor(obs['mask'])[None]
        e, ctx = self.encode(t['leo'], t['ue'], t['glob'])
        la = masked(self.leo_logits(e, ctx), t['mask'])[0]
        a = int(pick(la)) if follow is None else follow[0]
        z = (torch.cat([self.chosen(e, torch.tensor([a])), ctx], -1) if self.conditioned else ctx)[0]
        env.begin(a)
        uf, um, xs, logp = [], [], [], [float(la[a])]
        for i in range(env.c.ues):
            f, m = env.ue()
            if not self.masks:
                m = np.array([False, True, True])
            x, lp = int(np.argmax(m)), 0.0
            if m.sum() > 1:
                g = torch.as_tensor(f if self.conditioned else f[:N_STATIC])
                lx = masked(self.ue_head(torch.cat([g, z])), torch.as_tensor(m))
                x = int(pick(lx)) if follow is None else int(follow[1][i])
                lp = float(lx[x])
            env.assign(x)
            uf.append(f), um.append(m), xs.append(x), logp.append(lp)
        return dict(obs, a=a, uf=np.array(uf), um=np.array(um), x=np.array(xs), logp=np.array(logp, np.float32),
                    v=float(self.value(ctx)))


class Critic(nn.Module):
    """Q(s, A, X) for DDPG / SAC; A [B, S+1] and X [B, U, 3] are (relaxed) one-hot vectors."""

    def __init__(self, d=64):
        super().__init__()
        self.leo_enc, self.ue_enc = mlp(N_LEO, d, d), mlp(N_STATIC + 4, d, d)
        self.q = mlp(3 * d + N_GLOBAL + 2, 2 * d, d, 1)

    def forward(self, b, a, x):
        e = self.leo_enc(b['leo'])
        sel = a[:, 1:, None]
        share = (sel * b['share']).sum(1)                     # LEO time each UE needs on the chosen LEO
        ue = self.ue_enc(torch.cat([b['ue'], x, share[..., None]], -1)).mean(1)
        load = torch.stack([(x[..., 1] * b['ue'][..., 3]).mean(1) * 5, (x[..., 2] * share).sum(1)], -1)
        return self.q(torch.cat([(sel * e).sum(1), e.mean(1), ue, b['glob'], load], -1)).squeeze(-1)
