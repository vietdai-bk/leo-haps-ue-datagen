"""RZF precoding + SCA power allocation of the HAPS for one slot (steps 4-5 of AM-PPO-SCA).

The DRL agent chooses a (backhaul LEO) and x (UE association). For the UEs with x[u] == 1 this module returns
the HAPS beamformers w [N_A, U] and the sensing powers p_sen [K]:

1. Sensing power (HAPS only): each feasible target gets exactly its minimum power P_q,min (cheapest first, within the sensing
   cap; dataset_loader.sensing_power). More power cannot raise Q_q,sen above 1 and only adds interference and uses
   budget, so the minimum is enough. P_com = P_H,max - sum_q P_q is left for communication (C5).
   Critical communication comes before sensing: if C1 fails, targets are deferred (most power first) until it holds;
   if deferring all of them does not help, sensing is kept.
2. RZF directions V = Hᴴ (H Hᴴ + α I)⁻¹, α = n σ² / P_com (rows of H are h_uᴴ), columns normalized.
3. Communication power p >= 0, sum p <= P_com:
       max  sum_u ω_u min(1, R_u(p) / R_u,req)      s.t.  R_u(p) >= R_u,req for critical u   (C1)
       and the delivered rates r_u = min(R_u, R_u,req, backhaul left) sum to at most C_BH   (C7)
       R_u(p) = B log2(1 + p_u g_uu / (sum_{v≠u} p_v g_uv + I_u,sen + σ²)),   g_uv = |h_uᴴ v_v|²
   a) closed form: if every demand can be met, the minimum-power solution of the SINR-target system
      (I - diag(Γ) F) p = diag(Γ) η  (F_uv = g_uv/g_uu, η_u = (I_u,sen + σ²)/g_uu) gives every Q_u = 1: optimal.
   b) otherwise SCA: R_u = B [log2 S_u(p) - log2 I_u(p)] with S_u, I_u affine in p. Replacing log2 I_u by its
      tangent at the previous iterate gives a concave lower bound, tight there, so each convex subproblem
      (epigraph form, solved by an interior-point method) does not decrease the objective. If C1 cannot be met, it is relaxed
      (critical users then keep priority through their weight ω_C) and info['c1_met'] is False.
      C7 is linear in the epigraph variables. dataset_loader.allocate shares C_BH in priority order.

    w, p_sen, info = rzf_sca(o, a, x)              # o = Episode.slot(t)
    res = allocate(o, a, x, w, p_sen)              # delivered rate per UE -> slot_reward(o, a, x, p_sen, res['rate_bps'])
"""
import numpy as np

from leo_haps_ue_datagen.v3.dataset_loader import allocate, sensing_interference, sensing_power

LN2 = np.log(2.0)


def rzf_directions(h_sel, noise_w, p_com):
    """Unit-norm RZF directions V [N_A, n] for channels h_sel [n, N_A] (received signal h_uᴴ v)."""
    hc = h_sel.conj() / np.sqrt(noise_w)                  # rows h_uᴴ, scaled by the noise for conditioning
    n = hc.shape[0]
    v = hc.conj().T @ np.linalg.inv(hc @ hc.conj().T + (n / max(p_com, 1e-30)) * np.eye(n))
    return v / np.linalg.norm(v, axis=0, keepdims=True)


def min_power_for_targets(g, ext, gamma):
    """Minimum powers reaching SINR targets gamma, or None if the targets are infeasible at any power.
    g [n, n] received power per watt (g[u, v]: beam v at UE u); ext [n] noise + sensing interference."""
    d = np.diag(g)
    f = g / d[:, None]
    np.fill_diagonal(f, 0.0)
    m = gamma[:, None] * f
    if m.size and np.max(np.abs(np.linalg.eigvals(m))) >= 1:
        return None
    p = np.linalg.solve(np.eye(len(d)) - m, gamma * ext / d)
    return p if np.all(p >= 0) else None


class _Problem:
    """Power problem in normalized units: p̂ = p / P_com, gains and interference relative to the noise."""

    def __init__(self, g, ext, noise_w, p_com, bw_hz, req, weight, critical, cap_bps=np.inf, order=None):
        self.gn = g * p_com / noise_w
        self.en = ext / noise_w
        self.goff = self.gn.copy()
        np.fill_diagonal(self.goff, 0.0)
        self.bw, self.req, self.crit = bw_hz, req, critical
        self.w = weight / weight.sum()
        self.n = len(req)
        self.cap = cap_bps                                 # C_BH, shared in priority order like allocate()
        self.order = np.arange(self.n) if order is None else order

    def rates(self, p):
        s = self.gn @ p + self.en
        return self.bw * np.log2(s / (s - np.diag(self.gn) * p))

    def objective(self, p):
        want = np.minimum(self.req, self.rates(p))[self.order]
        got = np.clip(self.cap - (np.cumsum(want) - want), 0.0, want)
        return float(self.w[self.order] @ (got / self.req[self.order]))

    def c1_met(self, p):
        return bool(np.all(self.rates(p)[self.crit] >= self.req[self.crit] * (1 - 1e-6)))

    def start(self):
        """(p0, hard_c1): strictly positive powers; hard_c1 if the critical demands fit in the power budget and C_BH,
        and then p0 meets them strictly (their minimum powers, with a little power left for the other UEs)."""
        n, crit = self.n, np.flatnonzero(self.crit)
        equal = np.full(n, 0.99 / n)
        if crit.size == 0 or self.req[crit].sum() > self.cap:
            return equal, False
        g, gamma = self.gn[np.ix_(crit, crit)], 2.0 ** (self.req[crit] / self.bw) - 1.0
        for slack in (1e-1, 1e-2, 1e-3, 1e-4):
            pc = min_power_for_targets(g, self.en[crit], gamma * (1 + slack))
            if pc is None or pc.sum() >= 1 - slack / 10:
                continue
            p = np.zeros(n)
            p[crit] = pc
            left = (1 - pc.sum()) / 2
            for _ in range(40):                            # other UEs: as much as keeps the critical rates strict
                q = np.where(self.crit, p, left / n)
                if np.all(self.rates(q)[crit] > self.req[crit] * (1 + 1e-9)):
                    return q, True
                left /= 2
        return equal, False

    def subproblem(self, p0, hard_c1, gap=1e-4):
        """One SCA step around p0 (interior point: log barrier + Newton); returns (p, converged).
        Variables p and t (satisfied share of each demand; t = 1 for critical UEs under hard C1)."""
        n, gn, goff = self.n, self.gn, self.goff
        i0 = goff @ p0 + self.en
        scale = self.bw / LN2 / self.req
        fixed = self.crit & hard_c1
        free = np.flatnonzero(~fixed)
        cap = (self.cap - self.req[fixed].sum()) / self.req.sum() if np.isfinite(self.cap) else 1e9
        cost, w = self.req[free] / self.req.sum(), self.w[free]
        if cap <= 1e-9:                                    # backhaul used up by the critical UEs
            return p0, True

        def lower_rate(p):                                 # concave bound of R_u(p) / R_u,req, tight at p0
            s = gn @ p + self.en
            return scale * (np.log(s / i0) - (goff @ (p - p0)) / i0), s

        def slacks(p, t):
            r, s = lower_rate(p)
            full = np.ones(n)
            full[free] = t
            return r - full, s

        def barrier(p, t, tau):
            if min(p.min(), 1 - p.sum(), t.min(initial=1), (1 - t).min(initial=1), cap - cost @ t) <= 0:
                return np.inf
            e, _ = slacks(p, t)
            if e.min() <= 0:
                return np.inf
            return (-tau * (w @ t) - np.log(e).sum() - np.log(p).sum() - np.log(1 - p.sum())
                    - np.log(t).sum() - np.log(1 - t).sum() - np.log(cap - cost @ t))

        p = p0.copy()
        t = 0.9 * np.minimum(1.0, lower_rate(p)[0][free])
        t *= min(1.0, 0.9 * cap / max(cost @ t, 1e-30))
        m, tau = 2 * n + 2 * free.size + 2, 50.0
        if not np.isfinite(barrier(p, t, tau)):
            return p0, False
        while True:
            for _ in range(30):
                e, s = slacks(p, t)
                jac = scale[:, None] * (gn / s[:, None] - goff / i0[:, None])
                room, left = 1 - p.sum(), cap - cost @ t
                grad = np.r_[-(jac / e[:, None]).sum(axis=0) - 1 / p + 1 / room,
                             -tau * w + 1 / e[free] - 1 / t + 1 / (1 - t) + cost / left]
                je, gs = jac / e[:, None], gn * (np.sqrt(scale / e) / s)[:, None]
                hess = np.empty((n + free.size,) * 2)
                hess[:n, :n] = je.T @ je + gs.T @ gs + np.diag(1 / p ** 2) + 1 / room ** 2
                hess[:n, n:] = -(je[free] / e[free][:, None]).T
                hess[n:, :n] = hess[:n, n:].T
                hess[n:, n:] = np.diag(1 / e[free] ** 2 + 1 / t ** 2 + 1 / (1 - t) ** 2) + np.outer(cost, cost) / left ** 2
                d = 1 / np.sqrt(np.diag(hess))             # symmetric scaling: the barrier terms span many decades
                step = -d * np.linalg.solve(hess * d[:, None] * d[None, :], d * grad)
                dec = -grad @ step
                if dec < 1e-3:
                    break
                f, a = barrier(p, t, tau), 1.0
                while a > 1e-10 and not barrier(p + a * step[:n], t + a * step[n:], tau) <= f - 0.1 * a * dec:
                    a /= 2
                if a <= 1e-10:
                    break
                p, t = p + a * step[:n], t + a * step[n:]
            if m / tau < gap:
                return p, True
            tau *= 30


def sca_power(prob, max_iter=10, tol=1e-3):
    """SCA from prob.start(). Returns (p, objective, iterations, c1_met)."""
    p, hard = prob.start()                                 # C1 hard when feasible, else soft (weights)
    best, it = prob.objective(p), 0
    for it in range(1, max_iter + 1):
        q, ok = prob.subproblem(p, hard)
        val = prob.objective(q) if ok else -np.inf
        if val < best:                                     # inexact subproblem: keep the better point and stop
            break
        improved, p, best = val - best, q, val
        if improved < tol:
            break
    return p, best, it, prob.c1_met(p)


def rzf_sca(o, a, x, max_iter=10, tol=1e-3):
    """Beamformers w [N_A, U], sensing powers p_sen [K] and info for the action (a, x) of slot o."""
    p_sen = sensing_power(o)
    first = _solve(o, a, x, p_sen, max_iter, tol)
    w, info = first
    trial = p_sen.copy()
    while not info['c1_met'] and trial.any():              # critical communication before sensing
        trial[np.argmax(trial)] = 0.0
        w, info = _solve(o, a, x, trial, max_iter, tol)
    if info['c1_met']:
        return w, trial, info
    return first[0], p_sen, first[1]


def _solve(o, a, x, p_sen, max_iter, tol):
    """RZF directions and communication powers for fixed sensing powers."""
    c = o['c']
    x = np.asarray(x)
    h = o['haps_csi'].astype(np.complex128)
    w = np.zeros((h.shape[1], h.shape[0]), np.complex128)
    sel = np.flatnonzero(x == 1)
    info = dict(path='none', iterations=0, objective=1.0, c1_met=True, power_w=0.0, n_haps=int(sel.size))
    p_com = c.haps_power_w - float(p_sen.sum())
    if sel.size == 0 or p_com <= 0:
        return w, info
    noise = float(o['haps_noise_w'])
    ext = sensing_interference(o, p_sen)[sel] + noise
    v = rzf_directions(h[sel], noise, p_com)
    g = np.abs(h[sel].conj() @ v) ** 2
    req = np.asarray(o['required_rate_bps'], float)[sel]
    cls = np.asarray(o['ue_class'])[sel]
    weight = np.array([c.weight_c, c.weight_i, c.weight_n])[cls]
    prob = _Problem(g, ext, noise, p_com, c.haps_bw_hz, req, weight, cls == 0,
                    float(o['bh_capacity_bps'][a - 1]) if a > 0 else 0.0, np.argsort(cls, kind='stable'))

    p = min_power_for_targets(g, ext, 2.0 ** (req / c.haps_bw_hz) - 1.0)
    if p is not None and p.sum() <= p_com * (1 + 1e-9):
        info.update(path='closed_form', objective=prob.objective(p / p_com))
    else:
        pn, val, it, c1 = sca_power(prob, max_iter, tol)
        p = pn * p_com
        info.update(path='sca', iterations=it, objective=val, c1_met=c1)
    w[:, sel] = v * np.sqrt(p)[None, :]
    info['power_w'] = float(p.sum())
    return w, info


def solve_slot(o, a, x, **kw):
    """RZF + SCA, then the delivered rates (backhaul and LEO TDMA limits). Returns (result, p_sen, info)."""
    w, p_sen, info = rzf_sca(o, a, x, **kw)
    return allocate(o, a, x, w, p_sen), p_sen, info
