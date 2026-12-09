"""Load a v3 episode and expose its per-slot state, action masks and the MRT smoke heuristic.

Action of one slot:
  a in {0..S}      backhaul satellite (0 = none; HAPS traffic then has no backhaul)
  x[u] in {0,1,2}  UE association: 0 outage, 1 HAPS, 2 the selected LEO (direct link)
  w [N_A, U]       HAPS beamformers (column u is zero unless x[u] == 1)
  p_sen [K]        HAPS sensing power per target (sensing is HAPS-only; target k is critical UE sensing_target_ue[k])
Sensing beam k is sqrt(p_sen[k] / N_A) * sensing_steering[k], a co-channel radar waveform: it interferes with every
UE except target k itself, which knows its own sensing sequence and removes it (assumption).
The heuristic is a pipeline smoke test.
"""
import json
from pathlib import Path

import numpy as np

from leo_haps_ue_datagen.v3 import config as config_mod

# Per-slot state used by masks / heuristic / allocator. Arrays with a leading T axis are sliced at t.
SLOT_FIELDS = ('bh_available', 'bh_capacity_bps', 'bh_rst_oracle_s', 'haps_available', 'haps_csi', 'haps_noise_w',
               'leo_available', 'leo_full_rate_bps', 'required_rate_bps', 'ue_class', 'sensing_target_ue',
               'sensing_coupling_gain', 'sensing_required_w', 'sensing_feasible', 'sensing_snr_per_w')
TIME_FIELDS = {'bh_available', 'bh_capacity_bps', 'bh_rst_oracle_s', 'haps_available', 'haps_csi', 'leo_available',
               'leo_full_rate_bps', 'required_rate_bps', 'sensing_coupling_gain', 'sensing_required_w',
               'sensing_feasible', 'sensing_snr_per_w'}


class _NpyDir:
    def __init__(self, path):
        self.path, self.cache = Path(path), {}

    def __getitem__(self, name):
        if name not in self.cache:
            self.cache[name] = np.load(self.path / f'{name}.npy', allow_pickle=False)
        return self.cache[name]


class Episode:
    """Episode(path) reads a written episode folder; Context builds one in memory (arr = the Context)."""

    def __init__(self, path):
        path = Path(path)
        self.c = config_mod.load(path / 'config.json')
        self.meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        self.arr = _NpyDir(path)

    def __getitem__(self, name):
        return self.arr[name]

    def slot(self, t):
        o = {k: (self.arr[k][t] if k in TIME_FIELDS else self.arr[k]) for k in SLOT_FIELDS}
        o['c'] = self.c
        return o


def ue_order(o):
    """Priority order: class (critical first), then UE index."""
    return np.argsort(o['ue_class'], kind='stable')


def mask_a(o):
    """C2: exactly one available LEO; index 0 (none) only when no LEO is available."""
    ok = np.asarray(o['bh_available'], bool)
    return np.concatenate([[not ok.any()], ok])


def mask_x(o, a, prefix, u):
    """Allowed association of UE u given backhaul choice a and the choices of UEs earlier in ue_order.
    Connectable nodes whose remaining resource (backhaul capacity / LEO time) carries the whole demand of u; if none
    does, every connectable node (partial rate). C3: outage only for a UE that no node can reach."""
    n_haps = sum(1 for x in prefix if x == 1)
    haps_ok = a > 0 and bool(o['haps_available'][u]) and n_haps < o['c'].max_streams
    leo_ok = a > 0 and bool(o['leo_available'][a - 1, u])
    if a > 0:
        req, full = np.asarray(o['required_rate_bps'], float), o['leo_full_rate_bps'][a - 1]
        before, chosen = ue_order(o)[:len(prefix)], np.asarray(prefix, int)
        on_h, on_l = before[chosen == 1], before[chosen == 2]
        haps_fits = haps_ok and req[u] <= o['bh_capacity_bps'][a - 1] - req[on_h].sum()
        leo_fits = leo_ok and req[u] / full[u] <= 1 - (req[on_l] / full[on_l]).sum()
        if haps_fits or leo_fits:
            haps_ok, leo_ok = haps_fits, leo_fits
    return np.array([not (haps_ok or leo_ok), haps_ok, leo_ok])


def sensing_power(o):
    """Nominal sensing power (rzf_sca defers targets when critical UEs would miss their rate): each feasible target gets exactly its minimum power, cheapest
    targets first, while the total stays within the sensing cap; a target that does not fit gets 0 (outage)."""
    req = np.asarray(o['sensing_required_w'], float)
    ok = np.asarray(o['sensing_feasible'], bool)
    p, left = np.zeros(req.shape), float(o['c'].sensing_power_w)
    for k in np.argsort(req, kind='stable'):
        if ok[k] and req[k] <= left:
            p[k] = req[k]
            left -= req[k]
    return p


def sensing_interference(o, p_sen):
    """[U] W received from the sensing beams; target UE k removes its own sensing waveform."""
    g = np.asarray(o['sensing_coupling_gain'], float)              # [U, K] W per W of sensing power
    own = np.asarray(o['sensing_target_ue'])[None, :] == np.arange(g.shape[0])[:, None]
    return np.sum(g * np.asarray(p_sen)[None, :] * ~own, axis=1)


def mrt(o, x, p_sen):
    """MRT beams, communication power (P_H - sum of sensing power) split equally over HAPS UEs."""
    h = o['haps_csi'].astype(np.complex128)                       # [U, N_A]
    w = np.zeros((h.shape[1], h.shape[0]), np.complex128)
    sel = np.flatnonzero(np.asarray(x) == 1)
    if sel.size:
        p = max(0.0, o['c'].haps_power_w - float(np.sum(p_sen))) / sel.size
        hs = h[sel]
        w[:, sel] = (np.sqrt(p) * hs / np.linalg.norm(hs, axis=1, keepdims=True)).T
    return w


def smoke_action(o):
    cap = np.where(o['bh_available'], o['bh_capacity_bps'], -np.inf)
    a = int(np.argmax(cap)) + 1 if np.isfinite(cap).any() else 0
    x = np.zeros(len(o['ue_class']), np.int64)
    prefix = []
    for u in ue_order(o):
        m = mask_x(o, a, prefix, u)
        x[u] = 1 if m[1] else 2 if m[2] else 0
        prefix.append(x[u])
    p_sen = sensing_power(o)
    return a, x, mrt(o, x, p_sen), p_sen


def allocate(o, a, x, w, p_sen):
    """Delivered rate per UE in priority order: HAPS users share the selected backhaul capacity,
    LEO users share the selected satellite's TDMA time; nobody gets more than its demand."""
    h = o['haps_csi'].astype(np.complex128)
    sig = np.abs(h.conj() @ w) ** 2                               # [U, U]
    desired = np.diagonal(sig)
    sinr = desired / (np.maximum(0, sig.sum(axis=1) - desired) + sensing_interference(o, p_sen) + o['haps_noise_w'])
    haps_rate = o['c'].haps_bw_hz * np.log2(1 + sinr)
    rate = np.zeros(len(x))
    bh_left = float(o['bh_capacity_bps'][a - 1]) if a > 0 else 0.0
    time_left = 1.0
    for u in ue_order(o):
        req = float(o['required_rate_bps'][u])
        if x[u] == 1 and a > 0:
            rate[u] = min(req, haps_rate[u], bh_left)
            bh_left -= rate[u]
        elif x[u] == 2 and a > 0:
            full = float(o['leo_full_rate_bps'][a - 1, u])
            if full > 0:
                rate[u] = min(req, time_left * full)
                time_left -= rate[u] / full
    return dict(rate_bps=rate, haps_rate_bps=haps_rate, bh_left_bps=bh_left, leo_time_left=time_left)


def serving_onehot(a, x, n_sat):
    """[S+1, U] serving node of every UE: row 0 HAPS, row s the selected LEO s (direct link); all zero = outage."""
    x = np.asarray(x)
    m = np.zeros((n_sat + 1, len(x)), bool)
    m[0] = x == 1
    if a > 0:
        m[a] = x == 2
    return m


def slot_reward(o, a, x, p_sen, rate_bps, prev=None):
    """DRL reward of one slot (same formula as the runtime `reward` parameter).

      r = Q/W - lambda_deficit D/W - lambda_critical D_C/(N_C+K) - lambda_bh_ho H_BH - lambda_ue_ho H_UE/U

    Q = sum_u w_u Q_u + w_C sum_q Q_q,sen   weighted QoE; a sensing target counts as one more critical user
    D = sum_u w_u max(0, Qmin_u - Q_u) + w_C sum_q max(0, Qmin_C - Q_q,sen)
    D_C = critical part of D, unweighted (constraint C1 and critical sensing); W = sum_u w_u + K w_C
    Q_u = min(1, r_u / R_u), Q_q,sen = min(1, gamma_q / Gamma); H_BH, H_UE = 0.5 sum |one-hot(t) - one-hot(t-1)|.
    Q/W, D/W, D_C/(N_C+K) and H_UE/U lie in [0, 1], H_BH in {0, 1}.
    o: Episode.slot(t); (a, x, p_sen): the action; rate_bps: delivered rate after power allocation (e.g. SCA);
    prev: (a, x) of slot t-1, None at t = 0. Returns (reward, dict of terms).
    """
    c = o['c']
    cls = np.asarray(o['ue_class'])
    w = np.array([c.weight_c, c.weight_i, c.weight_n])[cls]
    qmin = np.array([c.qmin_c, c.qmin_i, c.qmin_n])[cls]
    q = np.minimum(1, np.asarray(rate_bps) / o['required_rate_bps'])
    q_sen = np.minimum(1, np.asarray(p_sen) * o['sensing_snr_per_w'] / 10 ** (c.sensing_min_snr_db / 10))
    gap, gap_sen = np.maximum(0, qmin - q), np.maximum(0, c.qmin_c - q_sen)
    crit, k = cls == 0, len(q_sen)
    W = w.sum() + k * c.weight_c
    t = dict(qoe=(q @ w + c.weight_c * q_sen.sum()) / W,
             deficit=(gap @ w + c.weight_c * gap_sen.sum()) / W,
             critical=(gap[crit].sum() + gap_sen.sum()) / (crit.sum() + k),
             handover_bh=0.0, handover_ue=0.0)
    if prev is not None:
        n_sat = len(o['bh_available'])
        a0, x0 = prev
        t['handover_bh'] = 0.5 * float(np.abs(np.eye(n_sat + 1)[a, 1:] - np.eye(n_sat + 1)[a0, 1:]).sum())
        t['handover_ue'] = 0.5 * float(np.abs(serving_onehot(a, x, n_sat).astype(int)
                                              - serving_onehot(a0, x0, n_sat).astype(int)).sum()) / len(cls)
    r = (t['qoe'] - c.lambda_deficit * t['deficit'] - c.lambda_critical * t['critical']
         - c.lambda_bh_ho * t['handover_bh'] - c.lambda_ue_ho * t['handover_ue'])
    return float(r), t
