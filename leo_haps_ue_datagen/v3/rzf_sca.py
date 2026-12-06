"""RZF precoding + SCA power allocation of the HAPS for one slot (steps 4-5 of AM-PPO-SCA).

The DRL agent chooses a (backhaul LEO) and x (UE association). For the UEs with x[u] == 1 this module returns
the HAPS beamformers w [N_A, U] and the sensing powers p_sen [K]:

1. Sensing power: each feasible target gets exactly its minimum power P_q,min (cheapest first, within the sensing
   cap; dataset_loader.sensing_power). More power cannot raise Q_q,sen above 1 and only adds interference and uses
   budget, so the minimum is optimal for the reward. P_com = P_H,max - sum_q P_q is left for communication.
2. RZF directions V = Hᴴ (H Hᴴ + α I)⁻¹, α = n σ² / P_com (rows of H are h_uᴴ), columns normalized.
3. Communication power p >= 0, sum p <= P_com:
       max  sum_u ω_u min(1, R_u(p) / R_u,req)      s.t.  R_u(p) >= R_u,req for critical u   (C1)
       R_u(p) = B log2(1 + p_u g_uu / (sum_{v≠u} p_v g_uv + I_u,sen + σ²)),   g_uv = |h_uᴴ v_v|²
   a) closed form: if every demand can be met, the minimum-power solution of the SINR-target system
      (I - diag(Γ) F) p = diag(Γ) η  (F_uv = g_uv/g_uu, η_u = (I_u,sen + σ²)/g_uu) gives every Q_u = 1: optimal.
   b) otherwise SCA: R_u = B [log2 S_u(p) - log2 I_u(p)] with S_u, I_u affine in p. Replacing log2 I_u by its
      tangent at the previous iterate gives a concave lower bound, tight there, so each convex subproblem
      (epigraph form, solved by SLSQP) does not decrease the objective. If C1 cannot be met, it is relaxed
      (critical users then keep priority through their weight ω_C) and info['c1_met'] is False.
The backhaul limit sum_u r_u <= C_BH is applied afterwards by dataset_loader.allocate, in priority order.

    w, p_sen, info = rzf_sca(o, a, x)              # o = Episode.slot(t)
    res = allocate(o, a, x, w, p_sen)              # delivered rate per UE -> slot_reward(o, a, x, p_sen, res['rate_bps'])
"""
import numpy as np
from scipy.optimize import minimize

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

    def __init__(self, g, ext, noise_w, p_com, bw_hz, req, weight, critical):
        self.gn = g * p_com / noise_w
        self.en = ext / noise_w
        self.goff = self.gn.copy()
        np.fill_diagonal(self.goff, 0.0)
        self.bw, self.req, self.crit = bw_hz, req, critical
        self.w = weight / weight.sum()
        self.n = len(req)

    def rates(self, p):
        s = self.gn @ p + self.en
        return self.bw * np.log2(s / (s - np.diag(self.gn) * p))

    def objective(self, p):
        return float(self.w @ np.minimum(1.0, self.rates(p) / self.req))

    def c1_met(self, p):
        return bool(np.all(self.rates(p)[self.crit] >= self.req[self.crit] * (1 - 1e-6)))

    def subproblem(self, p0, hard_c1):
        """One SCA step around p0; returns the new power vector (normalized) and the SLSQP success flag."""
        n, gn, goff = self.n, self.gn, self.goff
        i0 = goff @ p0 + self.en
        scale = self.bw / LN2 / self.req

        def lower_rate(p):                                 # r̃_u(p) / R_u,req, concave, = r_u(p0)/R_u at p0
            s = gn @ p + self.en
            return scale * (np.log(s) - np.log(i0) - (goff @ p + self.en - i0) / i0)

        def lower_rate_jac(p):
            s = gn @ p + self.en
            return scale[:, None] * (gn / s[:, None] - goff / i0[:, None])

        cons = [dict(type='ineq', fun=lambda z: 1.0 - z[:n].sum(),
                     jac=lambda z: np.r_[-np.ones(n), np.zeros(n)]),
                dict(type='ineq', fun=lambda z: lower_rate(z[:n]) - z[n:],
                     jac=lambda z: np.hstack([lower_rate_jac(z[:n]), -np.eye(n)]))]
        t_lo = np.where(self.crit & hard_c1, 1.0, 0.0)
        bounds = [(0.0, 1.0)] * n + list(zip(t_lo, np.ones(n)))
        z0 = np.r_[p0, np.clip(lower_rate(p0), t_lo, 1.0)]
        res = minimize(lambda z: -self.w @ z[n:], z0, jac=lambda z: np.r_[np.zeros(n), -self.w],
                       bounds=bounds, constraints=cons, method='SLSQP', options=dict(maxiter=200, ftol=1e-9))
        p = np.clip(res.x[:n], 0.0, 1.0)
        return p / max(1.0, p.sum()), bool(res.success)


def sca_power(prob, p_init, max_iter=10, tol=1e-4):
    """SCA from p_init (normalized). Returns (p, objective, iterations, c1_met)."""
    hard = True                                            # try C1 as a hard constraint first
    p, best, it = p_init, prob.objective(p_init), 0
    for it in range(1, max_iter + 1):
        q, ok = prob.subproblem(p, hard)
        if hard and not (ok and prob.c1_met(q)):
            hard = False                                   # C1 infeasible here: keep it soft (weights)
            q, ok = prob.subproblem(p, hard)
        val = prob.objective(q)
        if val < best - 1e-9:                              # inexact subproblem: keep the better point and stop
            break
        improved, p, best = val - best, q, val
        if improved < tol:
            break
    return p, best, it, prob.c1_met(p)


def rzf_sca(o, a, x, max_iter=10, tol=1e-4):
    """Beamformers w [N_A, U], sensing powers p_sen [K] and info for the action (a, x) of slot o."""
    c = o['c']
    x = np.asarray(x)
    p_sen = sensing_power(o)
    h = o['haps_csi'].astype(np.complex128)
    w = np.zeros((h.shape[1], h.shape[0]), np.complex128)
    sel = np.flatnonzero(x == 1)
    info = dict(path='none', iterations=0, objective=1.0, c1_met=True, power_w=0.0, n_haps=int(sel.size))
    p_com = c.haps_power_w - float(p_sen.sum())
    if sel.size == 0 or p_com <= 0:
        return w, p_sen, info
    noise = float(o['haps_noise_w'])
    ext = sensing_interference(o, p_sen)[sel] + noise
    v = rzf_directions(h[sel], noise, p_com)
    g = np.abs(h[sel].conj() @ v) ** 2
    req = np.asarray(o['required_rate_bps'], float)[sel]
    cls = np.asarray(o['ue_class'])[sel]
    weight = np.array([c.weight_c, c.weight_i, c.weight_n])[cls]
    prob = _Problem(g, ext, noise, p_com, c.haps_bw_hz, req, weight, cls == 0)

    p = min_power_for_targets(g, ext, 2.0 ** (req / c.haps_bw_hz) - 1.0)
    if p is not None and p.sum() <= p_com * (1 + 1e-9):
        info.update(path='closed_form', objective=prob.objective(p / p_com))
    else:
        # start from the better of equal power and the (rescaled) SINR-target powers
        starts = [np.full(sel.size, 1.0 / sel.size)]
        if p is not None:
            starts.append(p / p.sum())
        p0 = max(starts, key=prob.objective)
        pn, val, it, c1 = sca_power(prob, p0, max_iter, tol)
        p = pn * p_com
        info.update(path='sca', iterations=it, objective=val, c1_met=c1)
    w[:, sel] = v * np.sqrt(p)[None, :]
    info['power_w'] = float(p.sum())
    return w, p_sen, info


def solve_slot(o, a, x, **kw):
    """RZF + SCA, then the delivered rates (backhaul and LEO TDMA limits). Returns (result, p_sen, info)."""
    w, p_sen, info = rzf_sca(o, a, x, **kw)
    return allocate(o, a, x, w, p_sen), p_sen, info
