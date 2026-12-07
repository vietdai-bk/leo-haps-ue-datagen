"""Autoregressive masked PPO: pi(A, X | s) = pi(A | s) * prod_u pi(x_u | s, A, x_1 .. x_{u-1}).

  python -m drl.am_ppo train --data output/v3_paper_ku_STARLINK_20261206_24h --out runs/am_ppo
  python -m drl.am_ppo eval  --data output/v3_paper_ku_STARLINK_20261206_24h --model runs/am_ppo/best.pt --split test

Masks remove infeasible LEOs and nodes before sampling. The UEs assigned so far enter through the remaining backhaul
and LEO time and the beam overlap with the UEs already on the HAPS (Env.ue), so PPO updates need no recurrence.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from drl.env import N_GLOBAL, N_LEO, N_UE, RULES, Env, run_episode
from leo_haps_ue_datagen.v3.dataset_loader import Episode

N_STATIC = 8                                     # UE features known before A is chosen (first columns of Env.ue)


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

    def __init__(self, d=64):
        super().__init__()
        self.leo_enc, self.ue_enc = mlp(N_LEO, d, d), mlp(N_STATIC, d, d)
        self.ctx = mlp(2 * d + N_GLOBAL, d, d)
        self.leo_head, self.ue_head = mlp(2 * d, d, 1), mlp(N_UE + 2 * d, d, d, 3)
        self.value = mlp(d, d, 1)
        for head in (self.leo_head, self.ue_head):            # start close to uniform over the allowed actions
            nn.init.zeros_(head[-1].bias)
            head[-1].weight.data *= 0.01
        self.none = nn.Parameter(torch.zeros(1))              # score of "no LEO" (allowed only when none is available)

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

    def evaluate(self, b):
        e, ctx = self.encode(b['leo'], b['ue'], b['glob'])
        la = masked(self.leo_logits(e, ctx), b['mask'])
        z = torch.cat([self.chosen(e, b['a']), ctx], -1).unsqueeze(1).expand(-1, b['uf'].shape[1], -1)
        lx = masked(self.ue_head(torch.cat([b['uf'], z], -1)), b['um'])
        logp = la.gather(1, b['a'][:, None]).squeeze(1) + lx.gather(2, b['x'][..., None]).squeeze(2).sum(1)
        return logp, entropy(la) + entropy(lx).sum(1), self.value(ctx).squeeze(-1)

    @torch.no_grad()
    def act(self, env, obs, greedy=False):
        """Choose A and X for the current slot (env.begin / env.assign); returns the transition for PPO."""
        pick = (lambda lp: int(lp.argmax())) if greedy else (lambda lp: int(torch.multinomial(lp.exp(), 1)))
        t = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
        e, ctx = self.encode(t['leo'], t['ue'], t['glob'])
        la = masked(self.leo_logits(e, ctx), t['mask'])[0]
        a = pick(la)
        logp = float(la[a])
        z = torch.cat([self.chosen(e, torch.tensor([a])), ctx], -1)[0]
        env.begin(a)
        uf, um, xs = [], [], []
        for _ in range(env.c.ues):
            f, m = env.ue()
            if m.sum() == 1:
                x = int(np.argmax(m))
            else:
                lx = masked(self.ue_head(torch.cat([torch.as_tensor(f), z])), torch.as_tensor(m))
                x = pick(lx)
                logp += float(lx[x])
            env.assign(x)
            uf.append(f), um.append(m), xs.append(x)
        return dict(obs, a=a, uf=np.array(uf), um=np.array(um), x=np.array(xs), logp=logp, v=float(self.value(ctx)))


def gae(r, v, gamma, lam):
    """Advantages of a fragment; v has one more entry than r (bootstrap value, 0 at the episode end)."""
    adv, last = np.zeros(len(r)), 0.0
    for t in range(len(r) - 1, -1, -1):
        last = r[t] + gamma * v[t + 1] - v[t] + gamma * lam * last
        adv[t] = last
    return adv


def _init_worker():
    torch.set_num_threads(1)


def _load(state):
    p = Policy()
    p.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return p


def _rollout(job):
    """A fragment of `steps` slots from a random start of one training episode."""
    state, path, steps, seed, gamma, lam = job
    torch.manual_seed(seed)
    policy, env = _load(state), Env(Episode(path))
    env.reset()
    env.t = int(np.random.default_rng(seed).integers(0, max(1, env.c.slots - steps + 1)))
    obs, rows, rewards, infos = env._observe(), [], [], []
    while obs is not None and len(rows) < steps:
        rows.append(policy.act(env, obs))
        obs, r, info = env.step()
        rewards.append(r), infos.append(info)
    last = 0.0
    if obs is not None:
        with torch.no_grad():
            last = float(policy.value(policy.encode(*(torch.as_tensor(obs[k])[None] for k in ('leo', 'ue', 'glob')))[1]))
    v = np.array([row.pop('v') for row in rows] + [last])
    adv = gae(rewards, v, gamma, lam)
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    batch.update(adv=adv.astype(np.float32), ret=(adv + v[:-1]).astype(np.float32))
    return batch, float(np.mean(rewards))


def _evaluate(job):
    name, state, path = job
    if state is None:
        act = RULES[name]
    else:
        policy = _load(state)
        act = lambda env, obs: policy.act(env, obs, greedy=True)
    return name, run_episode(Env(Episode(path)), act)


def episodes(data, split):
    out = [(b, e) for b in sorted(Path(data).glob('batch_*')) for e in json.loads((b / 'manifest.json').read_text())['episodes']]
    paths = [str(b / e['path']) for b, e in out if e['split'] == split]
    if not paths:
        raise FileNotFoundError(f'no {split} episodes in {data}')
    return paths


def evaluate(pool, paths, state=None, rules=True):
    """{policy: mean metrics over the episodes}; the same episodes for every policy."""
    jobs = [(n, None, p) for p in paths for n in (RULES if rules else ())] + ([('AM-PPO', state, p) for p in paths] if state else [])
    res = pool.map(_evaluate, jobs, chunksize=1)
    return {n: {k: float(np.mean([m[k] for name, m in res if name == n])) for k in res[0][1]} for n in dict.fromkeys(r[0] for r in res)}


def show(table):
    for n, m in table.items():
        print(f'{n:30s}', ' '.join(f'{k} {v:.4f}' for k, v in m.items()), flush=True)


def update(policy, opt, b, args):
    n = len(b['a'])
    b = {k: torch.as_tensor(v) for k, v in b.items()}
    adv = (b['adv'] - b['adv'].mean()) / (b['adv'].std() + 1e-8)
    for epoch in range(args.epochs):
        for idx in torch.randperm(n).split(args.minibatch):
            logp, ent, v = policy.evaluate({k: t[idx] for k, t in b.items()})
            ratio = (logp - b['logp'][idx]).exp()
            loss_pi = -torch.min(ratio * adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
            loss = loss_pi + 0.5 * (v - b['ret'][idx]).square().mean() - args.entropy * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
        with torch.no_grad():
            lr = policy.evaluate(b)[0] - b['logp']
            kl = float((lr.exp() - 1 - lr).mean())
        if kl > args.kl:                         # the joint action has 1 + U parts: stop before the policy moves too far
            break
    return kl, epoch + 1, float(ent.detach().mean())


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = episodes(args.data, 'train'), episodes(args.data, 'validation')[:args.val_episodes]
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    state = lambda: {k: v.numpy().copy() for k, v in policy.state_dict().items()}
    best, log = -np.inf, []
    with mp.get_context('spawn').Pool(args.workers, _init_worker) as pool:
        show(evaluate(pool, va))
        for it in range(args.iterations + 1):
            if it % args.eval_every == 0 or it == args.iterations:
                m = evaluate(pool, va, state(), rules=False)['AM-PPO']
                print(f'validation at {it}:', end=' ')
                show({'AM-PPO': m})
                log.append(dict(iteration=it, validation=m))
                if m['reward'] > best:
                    best = m['reward']
                    torch.save(policy.state_dict(), out / 'best.pt')
            if it == args.iterations:
                break
            t0, st = time.time(), state()
            for g in opt.param_groups:
                g['lr'] = args.lr * (1 - it / args.iterations)
            jobs = [(st, tr[rng.integers(len(tr))], args.steps, int(rng.integers(2**31)), args.gamma, args.lam)
                    for _ in range(args.fragments)]
            frags = pool.map(_rollout, jobs, chunksize=1)
            b = {k: np.concatenate([f[0][k] for f in frags]) for k in frags[0][0]}
            kl, ep, ent = update(policy, opt, b, args)
            log.append(dict(iteration=it, reward=float(np.mean([f[1] for f in frags])), kl=kl))
            print(f'{it:4d} reward {log[-1]["reward"]:.4f} entropy {ent:.1f} kl {kl:.4f} epochs {ep} {time.time() - t0:.1f} s', flush=True)
            (out / 'log.json').write_text(json.dumps(log))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('train', 'eval'))
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='runs/am_ppo')
    ap.add_argument('--model', help='eval: trained policy (best.pt)')
    ap.add_argument('--split', default='test')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iterations', type=int, default=300)
    ap.add_argument('--fragments', type=int, default=32, help='rollout fragments per iteration')
    ap.add_argument('--steps', type=int, default=32, help='slots per fragment')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--minibatch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--gamma', type=float, default=0.9)
    ap.add_argument('--lam', type=float, default=0.9)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--kl', type=float, default=0.03)
    ap.add_argument('--entropy', type=float, default=1e-3)
    ap.add_argument('--eval-every', type=int, default=20)
    ap.add_argument('--val-episodes', type=int, default=6)
    args = ap.parse_args(argv)
    if args.mode == 'train':
        return train(args)
    st = {k: v.numpy() for k, v in torch.load(args.model, weights_only=True).items()} if args.model else None
    with mp.get_context('spawn').Pool(args.workers, _init_worker) as pool:
        show(evaluate(pool, episodes(args.data, args.split), st))


if __name__ == '__main__':
    main()
