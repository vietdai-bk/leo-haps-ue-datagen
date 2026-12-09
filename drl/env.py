"""Environment of AM-PPO-SCA: one step = one slot.

Order of a step (slides, steps 1-6; sensing stays on the HAPS, so there is no sensing assignment):
  A   env.mask_leo() -> choose the LEO a                               (C2)
  X   env.begin(a), then for each UE in priority order env.ue() -> (features, mask), env.assign(node)   (C3)
  P   env.step(): RZF directions + SCA powers                          (C1, C5, C7), then the reward
Reward: (1/U) sum_u w_u Q_u - lambda_critical * mean critical shortfall (C1) - lambda_bh_ho H_BH - lambda_ue_ho H_UE,
with H_BH = 0.5 sum_s |a_s(t) - a_s(t-1)| and H_UE the share of UEs that change their serving node.
"""
import numpy as np

from leo_haps_ue_datagen.v3.dataset_loader import mask_a, mask_x, slot_reward, ue_order
from leo_haps_ue_datagen.v3.rzf_sca import solve_slot

N_LEO, N_STATIC, N_UE, N_GLOBAL = 6, 9, 16, 4       # feature sizes; N_STATIC: UE features known before A


class Env:
    def __init__(self, episode):
        self.ep, self.c = episode, episode.c

    def reset(self):
        self.t, self.prev = 0, None
        return self._observe()

    def _observe(self):
        o = self.o = self.ep.slot(self.t)
        c = self.c
        self.req = np.asarray(o['required_rate_bps'], float)
        self.order = ue_order(o)
        full = np.asarray(o['leo_full_rate_bps'], float)
        self.share = np.where(full > 0, self.req / np.maximum(full, 1.0), 1.0).clip(0, 1)       # [S, U] LEO time per UE
        demand = self.req.sum()
        a0, x0 = self.prev if self.prev else (0, np.zeros(c.ues, int))
        cap = np.asarray(o['bh_capacity_bps'], float)
        leo = np.stack([o['bh_available'], cap / demand, o['bh_rst_oracle_s'] / 240.0, np.arange(1, c.satellites + 1) == a0,
                        self.share.sum(axis=1) / 2, np.mean(o['leo_available'], axis=1)], axis=1)
        h = np.asarray(o['haps_csi'])
        norm = np.linalg.norm(h, axis=1)
        self.corr = np.abs(h.conj() @ h.T) / np.outer(norm, norm)                                # beam overlap of UE pairs
        self.ue_static = np.column_stack([np.eye(3)[o['ue_class']], self.req / 20e6,
                                          np.log10(norm ** 2 / o['haps_noise_w']) / 5, np.eye(3)[x0],
                                          self.share[np.asarray(o['bh_available'], bool)].mean(axis=0)
                                          if np.any(o['bh_available']) else np.ones(c.ues)])
        glob = np.array([demand / 500e6, cap.max() / demand, np.sum(o['sensing_required_w']) / c.haps_power_w,
                         self.share[o['bh_available']].sum(axis=1).min() if o['bh_available'].any() else 2.0])
        return dict(leo=leo.astype(np.float32), ue=self.ue_static[self.order].astype(np.float32),
                    glob=glob.astype(np.float32), mask=mask_a(o))

    def apply(self, a, nodes):
        """Joint action without masks: nodes[i] in {1, 2} for the i-th UE in priority order."""
        self.begin(a)
        for n in nodes:
            self.assign(n)

    def begin(self, a):
        """Set A. An unavailable LEO (possible without masks) gives no service."""
        a = a if a > 0 and self.o['bh_available'][a - 1] else 0
        self.a, self.prefix, self.x = int(a), [], np.zeros(self.c.ues, np.int64)
        self.bh_left = self.o['bh_capacity_bps'][a - 1] / self.req.sum() if a > 0 else 0.0
        self.time_left = 1.0

    def ue(self):
        """Features and mask of the next UE, given A and the UEs already assigned."""
        u = self.order[len(self.prefix)]
        on_haps = self.x == 1
        overlap = self.corr[u, on_haps]
        f = np.r_[self.ue_static[u], self.share[self.a - 1, u] if self.a > 0 else 1.0, self.req[u] / self.req.sum() * 10,
                  self.bh_left, self.time_left, overlap.max(initial=0.0), np.square(overlap).sum() / 5,
                  len(self.prefix) / self.c.ues]
        return f.astype(np.float32), mask_x(self.o, self.a, self.prefix, u)

    def assign(self, node):
        """Assign the next UE. An unreachable node (possible without masks) gives no service."""
        u, o = self.order[len(self.prefix)], self.o
        reach = self.a > 0 and (o['haps_available'][u] if node == 1 else o['leo_available'][self.a - 1, u])
        node = int(node) if reach else 0
        self.x[u] = node
        self.prefix.append(node)
        if node == 1:
            self.bh_left -= self.req[u] / self.req.sum()
        elif node == 2:
            self.time_left -= self.share[self.a - 1, u]

    def step(self):
        """Power allocation and reward of (a, x). Returns (next observation or None, reward, info)."""
        o, c, a, x = self.o, self.c, self.a, self.x
        res, p_sen, sol = solve_slot(o, a, x)
        _, terms = slot_reward(o, a, x, p_sen, res['rate_bps'], self.prev)
        q = np.minimum(1.0, res['rate_bps'] / self.req)
        crit = np.asarray(o['ue_class']) == 0
        w = np.array([c.weight_c, c.weight_i, c.weight_n])[o['ue_class']]
        short = float(np.mean(1 - q[crit]))
        info = dict(objective=float(w @ q) / c.ues, qoe=float(w @ q / w.sum()), critical_ok=float(np.mean(q[crit] > 1 - 1e-5)),
                    bh_handover=terms['handover_bh'], ue_handover=terms['handover_ue'], sensing_on=float(np.mean(p_sen > 0)),
                    sca=float(sol['path'] == 'sca'))
        reward = info['objective'] - c.lambda_critical * short \
            - c.lambda_bh_ho * terms['handover_bh'] - c.lambda_ue_ho * terms['handover_ue']
        self.prev = (a, x)
        self.t += 1
        return (self._observe() if self.t < c.slots else None), reward, info


# Rule-based policies (masked): (backhaul rule, preferred node)
def rule_policy(backhaul, first):
    order = (first, 3 - first, 0)

    def associate(env, a):
        env.begin(a)
        for _ in range(env.c.ues):
            _, m = env.ue()
            env.assign(next(n for n in order if m[n]))
        return (env.x > 0).all() and env.bh_left >= -1e-9 and env.time_left >= -1e-9

    def act(env, obs):
        o = env.o
        if not np.any(o['bh_available']):
            return associate(env, 0)
        best = int(np.argmax(o['bh_capacity_bps'])) + 1
        if backhaul == 'keep':                     # stay until the LEO is lost, then the longest remaining service time
            a0 = env.prev[0] if env.prev else 0
            if not (a0 > 0 and o['bh_available'][a0 - 1]):
                a0 = int(np.argmax(np.where(o['bh_available'], o['bh_rst_oracle_s'], -1))) + 1
            associate(env, a0)
            return
        if backhaul == 'rst':                      # enough capacity first, then the longest remaining service time
            rst = np.where(o['bh_available'], o['bh_rst_oracle_s'], -1)
            for a in np.argsort(-rst)[:int(np.sum(o['bh_available']))] + 1:
                if associate(env, int(a)):
                    return
        associate(env, best)
    return act


RULES = {'HAPS-first, max capacity': rule_policy('max', 1), 'LEO-first, max capacity': rule_policy('max', 2),
         'LEO-first, capacity then RST': rule_policy('rst', 2), 'LEO-first, keep until lost': rule_policy('keep', 2)}


def run_episode(env, act):
    """Mean reward and mean info of one episode."""
    obs, rows = env.reset(), []
    while obs is not None:
        act(env, obs)
        obs, r, info = env.step()
        rows.append(dict(reward=r, **info))
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
