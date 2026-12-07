import numpy as np
import pytest

from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.context import Context
from leo_haps_ue_datagen.v3.dataset_loader import allocate, mrt, slot_reward, smoke_action
from leo_haps_ue_datagen.v3.rzf_sca import _Problem, min_power_for_targets, rzf_directions, rzf_sca, solve_slot

SMALL = dict(slots=20, ues=12, satellites=4, nx=4, ny=4, max_streams=8)


def slot_with_haps_users(scale=1.0, min_users=4):
    for seed in range(50):
        ctx = Context(config.profile('research_ku', **SMALL), seed, 'clear')
        for t in range(ctx.c.slots):
            o = dict(ctx._episode.slot(t))
            o['required_rate_bps'] = o['required_rate_bps'] * scale
            a, x, _, _ = smoke_action(o)
            if a > 0 and (x == 1).sum() >= min_users:
                return o, a, x
    pytest.fail('no slot with HAPS users')


def test_rzf_suppresses_interference():
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((4, 16)) + 1j * rng.standard_normal((4, 16))) * 1e-6
    v = rzf_directions(h, noise_w=1e-13, p_com=1e3)     # high SNR: RZF -> zero forcing
    g = np.abs(h.conj() @ v) ** 2
    assert np.allclose(np.linalg.norm(v, axis=0), 1)
    assert np.max(g - np.diag(np.diag(g))) < 1e-6 * np.min(np.diag(g))


def test_min_power_reaches_targets_exactly():
    rng = np.random.default_rng(1)
    g = rng.uniform(0.01, 0.1, (5, 5)) + np.diag(rng.uniform(1, 2, 5))
    ext, gamma = rng.uniform(0.1, 1, 5), rng.uniform(0.5, 2, 5)
    p = min_power_for_targets(g, ext, gamma)
    sig = np.diag(g) * p
    assert np.allclose(sig / (g @ p - sig + ext), gamma)
    assert min_power_for_targets(g, ext, gamma * 1e3) is None          # far too ambitious: infeasible


def test_closed_form_meets_every_demand_within_budget():
    o, a, x = slot_with_haps_users()
    w, p_sen, info = rzf_sca(o, a, x)
    assert info['path'] == 'closed_form' and info['objective'] == pytest.approx(1.0)
    res = allocate(o, a, x, w, p_sen)
    sel = x == 1
    assert np.all(res['haps_rate_bps'][sel] >= o['required_rate_bps'][sel] * (1 - 1e-6))
    assert np.sum(np.abs(w) ** 2) + p_sen.sum() <= o['c'].haps_power_w * (1 + 1e-9)
    assert np.allclose(p_sen, o['sensing_required_w'] * (p_sen > 0))   # sensing at its minimum power


def test_sca_improves_on_equal_power_when_overloaded():
    o, a, x = slot_with_haps_users(scale=400.0)
    w, p_sen, info = rzf_sca(o, a, x)
    assert info['path'] == 'sca' and info['iterations'] >= 1
    c = o['c']
    p_com = c.haps_power_w - p_sen.sum()
    p = np.sum(np.abs(w) ** 2, axis=0)
    assert np.all(p >= 0) and p.sum() <= p_com * (1 + 1e-6)
    sel = np.flatnonzero(x == 1)
    # objective of the same RZF directions with equal power is not better
    from leo_haps_ue_datagen.v3.dataset_loader import sensing_interference
    from leo_haps_ue_datagen.v3.rzf_sca import rzf_directions as rzf
    h = o['haps_csi'].astype(np.complex128)
    v = rzf(h[sel], float(o['haps_noise_w']), p_com)
    g = np.abs(h[sel].conj() @ v) ** 2
    cls = o['ue_class'][sel]
    prob = _Problem(g, sensing_interference(o, p_sen)[sel] + o['haps_noise_w'], float(o['haps_noise_w']), p_com,
                    c.haps_bw_hz, o['required_rate_bps'][sel], np.array([5.0, 3, 1])[cls], cls == 0,
                    float(o['bh_capacity_bps'][a - 1]), np.argsort(cls, kind='stable'))
    assert info['objective'] >= prob.objective(np.full(sel.size, 1 / sel.size)) - 1e-9
    assert info['objective'] == pytest.approx(prob.objective(p[sel] / p_com), abs=1e-6)
    if info['c1_met']:
        res = allocate(o, a, x, w, p_sen)
        crit = sel[cls == 0]
        assert np.all(res['haps_rate_bps'][crit] >= o['required_rate_bps'][crit] * (1 - 1e-6))


def test_solve_slot_beats_mrt_reward():
    o, a, x = slot_with_haps_users(scale=100.0)
    res, p_sen, _ = solve_slot(o, a, x)
    r_sca, _ = slot_reward(o, a, x, p_sen, res['rate_bps'])
    r_mrt, _ = slot_reward(o, a, x, p_sen, allocate(o, a, x, mrt(o, x, p_sen), p_sen)['rate_bps'])
    assert r_sca >= r_mrt - 1e-9
