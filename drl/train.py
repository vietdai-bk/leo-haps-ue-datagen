"""Train and compare AM-PPO-SCA (proposed), PPO-SCA, DDPG-SCA, SAC-SCA and masked rules.

  python -m drl.train train --algo am_ppo --data output/v3_paper_ku_STARLINK_20261206_24h --out runs/am_ppo
  (ablations: --algo ppo_mask, --algo ar_ppo; --init-rule: imitate a rule before PPO)
  python -m drl.train eval --data output/v3_paper_ku_STARLINK_20261206_24h --models runs/*/best.pt --out runs/test.json

Every algorithm sees the same episodes, state, reward, RZF + SCA and number of slots per iteration. The model with the
best validation reward is kept, with the way of choosing actions (most likely or sampled) that reached it.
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

from drl.env import RULES, Env, run_episode
from drl.off_policy import OBS, OffPolicy
from drl.policies import ALGOS, Policy
from leo_haps_ue_datagen.v3.dataset_loader import Episode


def gae(r, v, gamma, lam):
    """Advantages of a fragment; v has one more entry than r (bootstrap value, 0 at the episode end)."""
    adv, last = np.zeros(len(r)), 0.0
    for t in range(len(r) - 1, -1, -1):
        last = r[t] + gamma * v[t + 1] - v[t] + gamma * lam * last
        adv[t] = last
    return adv


def _init_worker():
    torch.set_num_threads(1)


def _load(algo, state):
    p = Policy(algo)
    p.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return p


def _rollout(job):
    """A fragment of `steps` slots from a random start of one training episode."""
    algo, state, path, steps, seed, gamma, lam = job
    torch.manual_seed(seed)
    policy, env = _load(algo, state), Env(Episode(path))
    env.reset()
    env.t = int(np.random.default_rng(seed).integers(0, max(1, env.c.slots - steps + 1)))
    off = algo in ('ddpg', 'sac')
    obs, rows, rewards = env._observe(), [], []
    while obs is not None and len(rows) < steps:
        row = policy.act(env, obs)
        if off:
            row = dict({k: obs[k] for k in ('leo', 'ue', 'glob')}, share=env.share[:, env.order].astype(np.float32), a=row['a'], x=row['x'])
        obs, r, _ = env.step()
        if off:
            nxt = row if obs is None else dict(obs, share=env.share[:, env.order].astype(np.float32))
            row.update({'next_' + k: nxt[k] for k in OBS}, r=np.float32(r), done=np.float32(obs is None))
        rows.append(row), rewards.append(r)
    if not off:
        last = 0.0
        if obs is not None:
            with torch.no_grad():
                last = float(policy.value(policy.encode(*(torch.as_tensor(obs[k])[None] for k in ('leo', 'ue', 'glob')))[1]))
        v = np.array([row.pop('v') for row in rows] + [last])
        adv = gae(rewards, v, gamma, lam)
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if not off:
        batch.update(adv=adv.astype(np.float32), ret=(adv + v[:-1]).astype(np.float32))
    return batch, float(np.mean(rewards))


INIT_RULE = 'HAPS-first, max capacity'            # best rule on the validation episodes


def _demonstrate(job):
    """INIT_RULE on one training episode, as PPO transitions with discounted returns."""
    algo, state, path, gamma = job
    policy, env = _load(algo, state), Env(Episode(path))
    obs, rows, rewards, rng = env.reset(), [], [], np.random.default_rng(0)
    while obs is not None:
        RULES[INIT_RULE](env, obs)
        rows.append(policy.act(env, obs, follow=(env.a, env.x[env.order].copy())))
        obs, r, _ = env.step()
        rewards.append(r)
        if obs is not None and rng.random() < 0.5:       # else the policy copies the previous LEO instead of the rule
            env.prev = (int(rng.choice(np.flatnonzero(obs['mask']))), env.prev[1])
            obs = env._observe()
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0] if k not in ('v', 'logp')}
    return dict(batch, ret=gae(rewards, np.zeros(len(rewards) + 1), gamma, 1.0).astype(np.float32))


def imitate(policy, opt, demos, args):
    """Fit the policy to the rule's actions and the value to its returns."""
    b = {k: torch.as_tensor(np.concatenate([d[k] for d in demos])) for k in demos[0]}
    for _ in range(args.init_epochs):
        for idx in torch.randperm(len(b['a'])).split(args.minibatch):
            logp, _, v = policy.evaluate({k: t[idx] for k, t in b.items()})
            loss = -logp.sum(1).mean() + 0.5 * (v - b['ret'][idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
    print(f'imitation of "{INIT_RULE}": {len(b["a"])} slots, final -log pi {-logp.sum(1).mean().item():.3f}', flush=True)


def _evaluate(job):
    name, algo, state, greedy, path = job
    if algo is None:
        act = RULES[name]
    else:
        torch.manual_seed(0)
        policy = _load(algo, state)
        act = lambda env, obs: policy.act(env, obs, greedy=greedy)
    ep = Episode(path)
    return dict(policy=name, episode=path, scenario=ep.meta['scenario'], **run_episode(Env(ep), act))


def episodes(data, split):
    out = [(b, e) for b in sorted(Path(data).glob('batch_*')) for e in json.loads((b / 'manifest.json').read_text())['episodes']]
    paths = [str(b / e['path']) for b, e in out if e['split'] == split]
    if not paths:
        raise FileNotFoundError(f'no {split} episodes in {data}')
    return paths


def evaluate(pool, paths, models=(), rules=True):
    """One row per policy and episode (the same episodes for every policy). models: (name, algo, state, greedy)."""
    policies = [(n, None, None, None) for n in (RULES if rules else ())] + list(models)
    return pool.map(_evaluate, [(*p, path) for path in paths for p in policies], chunksize=1)


def table(rows):
    """Mean of every metric per policy, and the reward per weather scenario."""
    out = {}
    for n in dict.fromkeys(r['policy'] for r in rows):
        sel = [r for r in rows if r['policy'] == n]
        out[n] = {k: float(np.mean([r[k] for r in sel])) for k in sel[0] if k not in ('policy', 'episode', 'scenario')}
        for s in sorted({r['scenario'] for r in sel}):
            out[n]['reward_' + s] = float(np.mean([r['reward'] for r in sel if r['scenario'] == s]))
    return out


def show(t):
    for n, m in t.items():
        print(f'{n:30s}', ' '.join(f'{k} {v:.4f}' for k, v in m.items()), flush=True)


def ppo_update(policy, opt, b, args):
    n = len(b['a'])
    b = {k: torch.as_tensor(v) for k, v in b.items()}
    adv = (b['adv'] - b['adv'].mean()) / (b['adv'].std() + 1e-8)
    for epoch in range(args.epochs):
        for idx in torch.randperm(n).split(args.minibatch):
            logp, ent, v = policy.evaluate({k: t[idx] for k, t in b.items()})
            ratio, g = (logp - b['logp'][idx]).sum(1).exp(), adv[idx]
            loss_pi = -torch.min(ratio * g, ratio.clamp(1 - args.clip, 1 + args.clip) * g).mean()
            loss = loss_pi + 0.5 * (v - b['ret'][idx]).square().mean() - args.entropy * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
        with torch.no_grad():
            lr = (policy.evaluate(b)[0] - b['logp']).sum(1)
            kl = float((lr.exp() - 1 - lr).mean())
        if kl > args.kl:                         # the joint action has 1 + U parts: stop before the policy moves too far
            break
    return dict(kl=kl, entropy=ent.mean().item())


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out or f'runs/{args.algo}')
    out.mkdir(parents=True, exist_ok=True)
    tr, va = episodes(args.data, 'train'), episodes(args.data, 'validation')[:args.val_episodes]
    policy, name = Policy(args.algo), ALGOS[args.algo]
    if args.algo in ('ddpg', 'sac'):
        learner = OffPolicy(policy, args)
        update = learner.update
    else:
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        update = lambda b: ppo_update(policy, opt, b, args)
    state = lambda: {k: v.numpy().copy() for k, v in policy.state_dict().items()}
    best, log = -np.inf, []
    with mp.get_context('spawn').Pool(args.workers, _init_worker) as pool:
        if args.init_rule:
            imitate(policy, opt, pool.map(_demonstrate, [(args.algo, state(), p, args.gamma) for p in tr], chunksize=1), args)
        for it in range(args.iterations + 1):
            if it % args.eval_every == 0 or it == args.iterations:
                st = state()
                m = table(evaluate(pool, va, [(g, args.algo, st, g == 'most likely') for g in ('most likely', 'sampled')], rules=False))
                print(f'{name}, validation at {it}:')
                show(m)
                mode = max(m, key=lambda g: m[g]['reward'])
                log.append(dict(iteration=it, validation=m[mode], mode=mode))
                if m[mode]['reward'] > best:
                    best = m[mode]['reward']
                    torch.save(dict(algo=args.algo, init_rule=args.init_rule, greedy=mode == 'most likely', state=policy.state_dict()), out / 'best.pt')
            if it < args.iterations:
                t0, st = time.time(), state()
                if args.algo not in ('ddpg', 'sac'):
                    opt.param_groups[0]['lr'] = args.lr * (1 - it / args.iterations)
                jobs = [(args.algo, st, tr[rng.integers(len(tr))], args.steps, int(rng.integers(2**31)), args.gamma, args.lam)
                        for _ in range(args.fragments)]
                frags = pool.map(_rollout, jobs, chunksize=1)
                stats = update({k: np.concatenate([f[0][k] for f in frags]) for k in frags[0][0]})
                log.append(dict(iteration=it, reward=float(np.mean([f[1] for f in frags])), **stats))
                print(f'{it:4d} reward {log[-1]["reward"]:.4f}', ' '.join(f'{k} {v:.4f}' for k, v in stats.items()),
                      f'{time.time() - t0:.1f} s', flush=True)
            (out / 'log.json').write_text(json.dumps(log))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('train', 'eval'))
    ap.add_argument('--algo', choices=ALGOS, default='am_ppo')
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', help='train: folder (default runs/<algo>); eval: JSON file with one row per policy and episode')
    ap.add_argument('--models', nargs='*', default=[], help='eval: best.pt files')
    ap.add_argument('--split', default='test')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iterations', type=int, default=300)
    ap.add_argument('--fragments', type=int, default=32, help='rollout fragments per iteration')
    ap.add_argument('--steps', type=int, default=32, help='slots per fragment')
    ap.add_argument('--minibatch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--gamma', type=float, default=0.98)
    ap.add_argument('--lam', type=float, default=0.9)
    ap.add_argument('--epochs', type=int, default=8, help='PPO')
    ap.add_argument('--clip', type=float, default=0.2, help='PPO')
    ap.add_argument('--kl', type=float, default=0.03, help='PPO')
    ap.add_argument('--entropy', type=float, default=1e-3, help='PPO')
    ap.add_argument('--init-rule', action='store_true', help=f'PPO algorithms: first imitate the rule "{INIT_RULE}"')
    ap.add_argument('--init-epochs', type=int, default=40)
    ap.add_argument('--updates', type=int, default=100, help='DDPG / SAC: gradient steps per iteration')
    ap.add_argument('--buffer', type=int, default=50000, help='DDPG / SAC: replay size in slots')
    ap.add_argument('--eval-every', type=int, default=20)
    ap.add_argument('--val-episodes', type=int, default=6)
    args = ap.parse_args(argv)
    if args.init_rule and args.algo in ('ddpg', 'sac'):
        ap.error('--init-rule is for the PPO algorithms')
    if args.mode == 'train':
        return train(args)
    models = []
    for path in args.models:
        m = torch.load(path, weights_only=True)
        name = ALGOS[m['algo']] + (' + rule init' if m['init_rule'] else '')
        models.append((name if name not in [x[0] for x in models] else f'{name} ({path})', m['algo'],
                       {k: v.numpy() for k, v in m['state'].items()}, m['greedy']))
    with mp.get_context('spawn').Pool(args.workers, _init_worker) as pool:
        rows = evaluate(pool, episodes(args.data, args.split), models)
    show(table(rows))
    if args.out:
        Path(args.out).write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
