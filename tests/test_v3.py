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
        a, x, _ = ctx.demo_action(t)
        prefix = []
        for u in ue_order(o):
            assert mask_x(o, a, prefix, u)[x[u]]
            prefix.append(x[u])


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
    assert meta['axes'] == dict(T=20, S=4, U=12, N_A=16)
    assert not (tmp_path / 'ds/train/episode_0001/haps_scatter.npy').exists() and 'haps_scatter' not in meta['files']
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
    with pytest.raises(ValueError):
        run(tle, tmp_path, split='train=1,test=1', slots=5, batches=[10 ** 6], log=lambda *a: None)
