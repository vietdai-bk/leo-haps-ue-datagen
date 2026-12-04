"""Load a v3 episode and expose its per-slot state, action masks and the MRT smoke heuristic.

Action of one slot:
  a in {0..S}      backhaul satellite (0 = none; HAPS traffic then has no backhaul)
  x[u] in {0,1,2}  UE association: 0 outage, 1 HAPS, 2 the selected LEO (direct link)
  w [N_A, U]       HAPS beamformers (column u is zero unless x[u] == 1)
The heuristic is a smoke test for the pipeline, never a training label.
"""
import json
from pathlib import Path

import numpy as np

from leo_haps_ue_datagen.v3 import config as config_mod

# Per-slot state used by masks / heuristic / allocator. Arrays with a leading T axis are sliced at t.
SLOT_FIELDS = ('bh_available', 'bh_capacity_bps', 'haps_available', 'haps_csi', 'haps_noise_w',
               'leo_available', 'leo_full_rate_bps', 'required_rate_bps', 'ue_class', 'sensing_interference_w',
               'sensing_reserved_w')
TIME_FIELDS = {'bh_available', 'bh_capacity_bps', 'haps_available', 'haps_csi', 'leo_available',
               'leo_full_rate_bps', 'required_rate_bps', 'sensing_interference_w', 'sensing_reserved_w'}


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
    return np.concatenate([[True], np.asarray(o['bh_available'], bool)])


def mask_x(o, a, prefix, u):
    """Allowed association of UE u given backhaul choice a and the choices of UEs earlier in ue_order."""
    n_haps = sum(1 for x in prefix if x == 1)
    haps_ok = a > 0 and bool(o['haps_available'][u]) and n_haps < o['c'].max_streams
    leo_ok = a > 0 and bool(o['leo_available'][a - 1, u])
    return np.array([True, haps_ok, leo_ok])


def mrt(o, x):
    """MRT beams, communication power (P_H - P_sen) split equally over HAPS UEs."""
    h = o['haps_csi'].astype(np.complex128)                       # [U, N_A]
    w = np.zeros((h.shape[1], h.shape[0]), np.complex128)
    sel = np.flatnonzero(np.asarray(x) == 1)
    if sel.size:
        p = max(0.0, o['c'].haps_power_w - float(o['sensing_reserved_w'])) / sel.size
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
    return a, x, mrt(o, x)


def allocate(o, a, x, w):
    """Delivered rate per UE in priority order: HAPS users share the selected backhaul capacity,
    LEO users share the selected satellite's TDMA time; nobody gets more than its demand."""
    h = o['haps_csi'].astype(np.complex128)
    sig = np.abs(h.conj() @ w) ** 2                               # [U, U]
    desired = np.diagonal(sig)
    sinr = desired / (np.maximum(0, sig.sum(axis=1) - desired) + o['sensing_interference_w'] + o['haps_noise_w'])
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
