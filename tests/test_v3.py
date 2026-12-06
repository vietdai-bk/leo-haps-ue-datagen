import json
from pathlib import Path

import numpy as np
import pytest

from leo_haps_ue_datagen.v3 import audit_parameters as audit
from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.build import build, parse_split
from leo_haps_ue_datagen.v3.context import Context
from leo_haps_ue_datagen.v3.dataset_loader import Episode, mask_x, ue_order
from leo_haps_ue_datagen.v3.model_helpers import rst, upa

SMALL = dict(slots=20, ues=12, satellites=4, nx=4, ny=4, max_streams=4)


def small(**kw):
    return config.profile('research_ku', **{**SMALL, **kw})


def ctx_with_backhaul(scenario='rain'):
    for seed in range(50):
        ctx = Context(small(), seed, scenario)
        if ctx['bh_available'].all(axis=1).any() and ctx['bh_available'].any(axis=1).all():
            return ctx
    pytest.fail('no seed with backhaul in every slot')


def test_audit_static_and_dynamic():
    errors, warnings, graph, cfg = audit.static_audit()
    assert errors == [] and warnings == []
    assert audit.dynamic_audit(graph, cfg) == []


def test_rst_oracle_and_censoring():
    o, c = rst(np.array([1, 1, 0, 1, 1, 1], bool), 2.0)
    assert o.tolist() == [4, 2, 0, 6, 4, 2]
    assert c.tolist() == [False, False, False, True, True, True]


def test_upa_layout():
    c = small()
    a = upa(c, 0.5, 0.0)            # phase advances along east (m, fastest index) only
    assert a.shape == (16,)
    assert np.allclose(a[:4], np.exp(-1j * np.pi * 0.5 * np.arange(4))) and np.allclose(a[4:8], a[:4])


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        small(critical_fraction=0.8, important_fraction=0.3)
    with pytest.raises(ValueError):
        small(sensing_power_w=1e3)


def test_heuristic_respects_constraints():
    ctx = ctx_with_backhaul()
    c = ctx.c
    rate, req = ctx['delivered_rate_bps'], ctx['required_rate_bps']
    assert np.all(rate <= req + 1e-6) and np.all(rate >= 0)
    assert np.all(ctx['haps_delivered_rate_bps'].sum(axis=1) <= ctx['selected_bh_capacity_bps'] + 1e-3)
    assert np.all(ctx['leo_time_used'] <= 1 + 1e-9)
    assert np.all(ctx['haps_total_power_w'] <= c.haps_power_w + 1e-9)
    assert np.all(ctx['x_haps'].sum(axis=1) <= c.max_streams)
    sel = ctx['selected_leo']
    assert np.all(ctx['mask_a'][np.arange(c.slots), sel])
    for t in range(c.slots):                          # every chosen association was allowed by the mask
        o = ctx._episode.slot(t)
        a, x, *_ = ctx.demo_action(t)
        prefix = []
        for u in ue_order(o):
            assert mask_x(o, a, prefix, u)[x[u]]
            prefix.append(x[u])


def test_config_rejects_bad_5qi_and_too_few_ues():
    with pytest.raises(ValueError):
        small(fiveqi_c=68)                              # not a standardized 5QI in FIVEQI
    with pytest.raises(ValueError):
        small(ues=3, sensing_targets=2)                 # needs K critical + 1 important + 1 normal


def test_datagen_sband_rates_and_5qi():
    c = config.profile('datagen_sband', slots=5)
    assert (c.rate_c_bps, c.rate_i_bps, c.rate_n_bps) == (3e6, 2e6, 1e6)
    ctx = Context(c, 3, 'clear')
    cls, q = ctx['ue_class'], ctx['ue_5qi']
    assert np.array_equal(q, np.array([67, 70, 9])[cls])
    assert np.array_equal(ctx['ue_gbr'], cls == 0)                    # only 5QI 67 is GBR
    assert np.array_equal(ctx['ue_pdb_ms'], np.array([100.0, 200.0, 300.0])[cls])
    ratio = ctx['required_rate_bps'][0] / np.array([3e6, 2e6, 1e6])[cls]
    assert np.all((ratio >= 0.8) & (ratio <= 1.2))


def test_sensing_targets_are_critical_ues():
    for seed in range(5):
        ctx = Context(small(), seed, 'clear')
        k = ctx['sensing_target_ue']
        assert k.shape == (2,) and len(set(k.tolist())) == 2
        assert np.all(ctx['ue_class'][k] == 0) and np.all(ctx['sensing_priority'] == 0)
        assert np.allclose(ctx['sensing_xyz'], ctx['ue_xyz'][:, k])     # the target moves with its UE
        assert np.allclose(ctx['sensing_distance_m'], ctx['haps_distance_m'][:, k], rtol=1e-6)
        snr = ctx['sensing_required_w'] * ctx['sensing_snr_per_w']      # minimum power reaches exactly Gamma
        assert np.allclose(snr, 10 ** (ctx.c.sensing_min_snr_db / 10))


def test_sensing_power_and_interference():
    ctx = ctx_with_backhaul()
    c, p = ctx.c, ctx['sensing_alloc_w']
    assert np.all(p.sum(axis=1) <= c.sensing_power_w + 1e-9)
    served = p > 0
    assert np.all(ctx['sensing_satisfied'] == served) and np.all(ctx['sensing_feasible'][served])
    assert np.allclose(ctx['haps_comm_power_w'] + p.sum(axis=1), c.haps_power_w)
    # a target UE does not see its own sensing beam, other UEs see all of them
    k, g = ctx['sensing_target_ue'], ctx['sensing_coupling_gain']
    other = np.setdiff1d(np.arange(c.ues), k)
    assert np.allclose(ctx['sensing_interference_w'][:, other], (g[:, other] * p[:, None, :]).sum(axis=2), rtol=1e-5)
    own = (g[:, k, :] * p[:, None, :]).sum(axis=2) - g[:, k, np.arange(len(k))] * p
    assert np.allclose(ctx['sensing_interference_w'][:, k], own, rtol=1e-5, atol=1e-30)
    # sensing counts as critical QoE
    assert np.allclose(ctx['network_qoe'], ctx['qoe'] @ ctx['priority_weight'] + c.weight_c * ctx['sensing_qoe'].sum(axis=1))


def test_slot_reward_matches_runtime_reward():
    from leo_haps_ue_datagen.v3.dataset_loader import slot_reward
    ctx = ctx_with_backhaul()
    prev = None
    for t in range(ctx.c.slots):
        o = ctx._episode.slot(t)
        a, x, w, p_sen = ctx.demo_action(t)
        r, terms = slot_reward(o, a, x, p_sen, ctx.demo_result(t)['rate_bps'], prev)
        assert np.isclose(r, ctx['reward'][t], atol=1e-9), t
        assert np.isclose(terms['qoe'], ctx['reward_qoe'][t]) and np.isclose(terms['critical'], ctx['reward_critical'][t])
        assert all(0 <= v <= 1 for v in terms.values())
        prev = (a, x)


def test_slot_reward_prioritizes_critical_users():
    from leo_haps_ue_datagen.v3.dataset_loader import slot_reward
    ctx = ctx_with_backhaul()
    o = ctx._episode.slot(0)
    a, x, w, p_sen = ctx.demo_action(0)
    full = o['required_rate_bps'].copy()
    cls = o['ue_class']
    r_full, _ = slot_reward(o, a, x, p_sen, full)
    drop = lambda u: slot_reward(o, a, x, p_sen, np.where(np.arange(len(full)) == u, 0, full))[0]
    loss_crit = r_full - drop(np.flatnonzero(cls == 0)[0])
    loss_norm = r_full - drop(np.flatnonzero(cls == 2)[0])
    assert loss_crit > 5 * loss_norm > 0                  # a critical outage costs far more than a normal one
    r_nosense, _ = slot_reward(o, a, x, np.zeros_like(p_sen), full)
    assert r_full - r_nosense > loss_norm                 # losing critical sensing is penalized like a critical user
    assert a > 0
    r_ho, t = slot_reward(o, a, x, p_sen, full, prev=(a % ctx.c.satellites + 1, x))   # came from another satellite
    assert t['handover_bh'] == 1.0 and np.isclose(r_full - r_ho, ctx.c.lambda_bh_ho + ctx.c.lambda_ue_ho * t['handover_ue'])


def test_rst_lookahead_matches_episode_and_removes_censoring():
    ctx = Context(small(rst_lookahead_s=300.0), 4, 'rain')
    ext = ctx.lookahead('bh_available')                   # builds the longer sibling context
    assert ext.shape == (ctx.lookahead_slots, ctx.c.satellites)
    for name in ('sat_xyz', 'bh_available', 'leo_available', 'leo_snr', 'ue_en'):
        assert np.array_equal(ctx._ext[name][:ctx.c.slots], ctx[name]), name   # same first T slots
    full = np.concatenate([ctx['bh_available'], ext])
    assert np.array_equal(ctx['bh_rst_oracle_s'], rst(full, ctx.c.dt_s)[0][:ctx.c.slots])
    assert not ctx['bh_rst_censored'].any() and not ctx['leo_rst_censored'].any()
    short = Context(small(rst_lookahead_s=0.0), 4, 'rain')            # old behaviour: cut at the episode end
    assert np.array_equal(short['bh_available'], ctx['bh_available'])
    assert np.all(short['bh_rst_oracle_s'] <= ctx['bh_rst_oracle_s'])


def test_datagen_sband_backhaul_settings():
    c = config.profile('datagen_sband')
    assert (c.satellites, c.fso_bw_hz, c.rst_lookahead_s) == (40, 15e6, 240.0)


def test_build_and_reload(tmp_path):
    c = small()
    m = build(c, tmp_path / 'ds', parse_split('train=2,test=1'), seed=5, log=lambda *_: None)
    assert [e['scenario'] for e in m['episodes']] == ['clear', 'rain', 'storm']
    ep = Episode(tmp_path / 'ds' / 'train/episode_0001')
    ctx = Context(c, 6, 'rain')
    o, ref = ep.slot(3), ctx._episode.slot(3)
    for k in o:
        if k != 'c':
            assert np.array_equal(o[k], ref[k]), k
    assert np.array_equal(ep['leo_snr'], ctx['leo_snr'])
    assert np.array_equal(np.load(tmp_path / 'ds/train/episode_0001/runtime_demo/reward.npy'), ctx['reward'])
    meta = json.loads((tmp_path / 'ds/train/episode_0001/metadata.json').read_text())
    assert meta['axes'] == dict(T=20, S=4, U=12, N_A=16, K=2)
    assert not (tmp_path / 'ds/train/episode_0001/haps_scatter.npy').exists() and 'haps_scatter' not in meta['files']
    assert not (tmp_path / 'ds/train/episode_0001/leo_fspl_db.npy').exists() and 'leo_fspl_db' in meta['not_saved']
    assert np.array_equal(ep['leo_pathloss_db'], ctx['leo_pathloss_db'])   # saved summary; parts recomputable
    with pytest.raises(FileExistsError):
        build(c, tmp_path / 'ds', parse_split('train=1'), log=lambda *_: None)


def test_tle_orbit_selects_visible_satellites():
    c = small(slots=5)
    ctx = Context(c, 0, 'clear', str(Path(__file__).resolve().parents[1] / 'data/STARLINK_20250810.txt'), '2025-08-10T06:00:00')
    assert ctx['sat_id'].min() > 40000                     # NORAD ids, not synthetic indices
    assert ctx['bh_elevation_deg'].min() > c.min_bh_elev_deg
    # look angles from the spherical-model HAPS equal the real WGS84 ones
    from leo_haps_ue_datagen import orbit as O
    tle = str(Path(__file__).resolve().parents[1] / 'data/STARLINK_20250810.txt')
    rec = next(r for r in O.load_catalog(tle) if r.sat_id == ctx['sat_id'][0])
    p, _, _ = O.propagate_ecef(rec.satrec, O.time_grid('2025-08-10T06:00:00', 5, 1.0))
    rng, el, _ = O.look_angles(p, c.lat_deg, c.lon_deg, c.haps_alt_m)
    assert np.allclose(el, ctx['bh_elevation_deg'][:, 0], atol=1e-9)
    assert np.allclose(rng, ctx['bh_distance_m'][:, 0], atol=1e-3)


def test_batches_cover_disjoint_windows_and_resume(tmp_path):
    from leo_haps_ue_datagen.v3.batches import parse_batches, run
    assert parse_batches('0-2,5') == [0, 1, 2, 5] and parse_batches('all') == 'all'
    tle = Path(__file__).resolve().parents[1] / 'data' / 'STARLINK_20261204.txt'
    root, _ = run(tle, tmp_path, split='train=1,test=1', slots=5, batches=[0, 1], log=lambda *a: None)
    eps = [e for b in (0, 1) for e in json.loads((root / f'batch_{b:02d}/manifest.json').read_text())['episodes']]
    assert len({e['seed'] for e in eps}) == 4 and len({e['start_utc'] for e in eps}) == 4
    msgs = []
    run(tle, tmp_path, split='train=1,test=1', slots=5, batches=[0, 1], log=msgs.append)
    assert not any(m.startswith('batch ') for m in msgs)
    # the notebook passes BATCHES as text: same batches, already finished -> nothing to run
    msgs = []
    assert run(tle, tmp_path, split='train=1,test=1', slots=5, batches='0-1', log=msgs.append)[1] == [0, 1]
    assert not any(m.startswith('batch ') for m in msgs)
    with pytest.raises(ValueError):
        run(tle, tmp_path, split='train=1,test=1', slots=5, batches=[10 ** 6], log=lambda *a: None)
    # a window centred on the epoch (notebook: the best day) is exactly covered, in its own folder and seeds
    hrs = 20 / 3600                                   # 20 s = 2 batches x 2 episodes x 5 s
    root_h, done = run(tle, tmp_path, split='train=1,test=1', slots=5, hours=hrs, log=lambda *a: None)
    assert done == [0, 1] and root_h != root and root_h.name.endswith('h')
    eps_h = [e for b in (0, 1) for e in json.loads((root_h / f'batch_{b:02d}/manifest.json').read_text())['episodes']]
    starts = sorted(np.datetime64(e['start_utc'], 's') for e in eps_h)
    assert np.all(np.diff(starts) == np.timedelta64(5, 's'))               # consecutive, no gap or overlap
    centre = starts[0] + np.timedelta64(10, 's')                           # window = [epoch - 10 s, epoch + 10 s)
    assert not {e['seed'] for e in eps_h} & {e['seed'] for e in eps}
    with pytest.raises(ValueError):
        run(tle, tmp_path, split='train=1,test=1', slots=5, hours=1 / 3600, log=lambda *a: None)
    from leo_haps_ue_datagen import orbit as O
    cat = O.load_catalog(str(tle))
    assert centre == np.sort([s.epoch for s in cat])[len(cat) // 2].astype('datetime64[s]')
