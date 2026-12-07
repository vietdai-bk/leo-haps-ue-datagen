"""The paper profile and the slide constraints C1, C2, C3, C5, C7 in masks and solver."""
import numpy as np
import pytest

from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.context import Context
from leo_haps_ue_datagen.v3.dataset_loader import mask_a, mask_x, smoke_action, ue_order
from leo_haps_ue_datagen.v3.rzf_sca import _Problem, rzf_sca, solve_slot


@pytest.fixture(scope='module')
def ctx():
    return Context(config.profile('paper_ku', slots=3, satellites=8), 3, 'clear')


def test_channels_follow_the_slides(ctx):
    storm = Context(ctx.c, 3, 'storm')
    assert ctx['haps_los'].all() and np.allclose(ctx['haps_pathloss_db'], ctx['haps_fspl_db'])
    assert np.all(storm['leo_pathloss_db'] > ctx['leo_pathloss_db'])            # Ku band: rain and cloud matter
    assert np.array_equal(storm['haps_pathloss_db'], ctx['haps_pathloss_db'])   # 2 GHz: they do not


def test_masks_enforce_c2_and_c3(ctx):
    o = dict(ctx._episode.slot(0))
    assert o['bh_available'].any() and not mask_a(o)[0]
    assert mask_a(dict(o, bh_available=np.zeros_like(o['bh_available'])))[0]
    a = int(np.argmax(o['bh_capacity_bps'])) + 1
    order = ue_order(o)
    u, v = order[:2]
    o['leo_available'] = np.ones_like(o['leo_available'])
    o['leo_full_rate_bps'] = np.full_like(o['leo_full_rate_bps'], 1e9)
    o['required_rate_bps'] = np.full(len(order), 0.6 * o['bh_capacity_bps'][a - 1])
    assert mask_x(o, a, [], u).tolist() == [False, True, True]
    assert mask_x(o, a, [1], v).tolist() == [False, False, True]                # backhaul left is too small
    o['required_rate_bps'] = np.full(len(order), 2e9)
    assert mask_x(o, a, [], u).tolist() == [False, True, True]                  # nothing fits: partial rate, no outage
    o['leo_available'] = np.zeros_like(o['leo_available'])
    o['haps_available'] = np.zeros_like(o['haps_available'])
    assert mask_x(o, a, [], u).tolist() == [True, False, False]


def test_solver_respects_power_and_backhaul(ctx):
    for t in range(ctx.c.slots):
        o = ctx._episode.slot(t)
        a, x, _, _ = smoke_action(o)
        w, p_sen, _ = rzf_sca(o, a, x)
        res = solve_slot(o, a, x)[0]
        assert np.sum(np.abs(w) ** 2) + p_sen.sum() <= ctx.c.haps_power_w * (1 + 1e-6)                 # C5
        assert res['rate_bps'][x == 1].sum() <= o['bh_capacity_bps'][a - 1] * (1 + 1e-9)                # C7


def test_sca_subproblem_spends_power_within_the_backhaul():
    # two equal users, backhaul for one: priority goes to the critical user 1
    prob = _Problem(np.eye(2), np.ones(2), 1.0, 1.0, 1.0, np.ones(2), np.array([1.0, 5.0]), np.array([False, True]),
                    cap_bps=1.0, order=np.array([1, 0]))
    p, ok = prob.subproblem(np.array([0.5, 0.5]), True)
    assert ok and prob.c1_met(p) and p[1] == pytest.approx(1.0, abs=1e-3)
    assert prob.objective(p) == pytest.approx(5 / 6, abs=1e-3)


def test_sensing_is_deferred_only_for_critical_users(ctx):
    o = dict(ctx._episode.slot(0))
    a = int(np.argmax(o['bh_capacity_bps'])) + 1
    x = np.zeros(ctx.c.ues, int)
    u = next(u for u in ue_order(o) if u not in o['sensing_target_ue'])         # a critical UE hit by the sensing beams
    x[u] = 1
    _, p_sen, info = rzf_sca(o, a, x)
    assert info['c1_met'] and (p_sen > 0).all()
    # demand between the rate with sensing and the rate without it
    h2 = np.sum(np.abs(o['haps_csi'][u]) ** 2)
    noise, bw, p_max = float(o['haps_noise_w']), ctx.c.haps_bw_hz, ctx.c.haps_power_w
    req = o['required_rate_bps'].copy()
    req[u] = bw * np.log2(1 + 0.999 * p_max * h2 / noise)
    cap = np.full_like(o['bh_capacity_bps'], 1e12)
    _, p_sen, info = rzf_sca(dict(o, required_rate_bps=req, bh_capacity_bps=cap), a, x)
    assert info['c1_met'] and not p_sen.any()
    req[u] *= 2                                                                  # hopeless: keep sensing
    _, p_sen, info = rzf_sca(dict(o, required_rate_bps=req, bh_capacity_bps=cap), a, x)
    assert not info['c1_met'] and (p_sen > 0).all()
