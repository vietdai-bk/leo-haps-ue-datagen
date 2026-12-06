"""Build a v3 per-parameter dataset: episodes split into train / validation / test.

  python -m leo_haps_ue_datagen.v3.build --profile research_ku --out output/v3 --split train=30,validation=5,test=5
  python -m leo_haps_ue_datagen.v3.build --tle data/STARLINK_20250810.txt --start 2025-08-10T06:00:00 ...

Episode folder: <data parameter>.npy, config_values/*.npy, runtime_demo/*.npy (MRT smoke heuristic,
an example only), config.json, metadata.json, validation_report.json. Root: config.json, manifest.json.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from leo_haps_ue_datagen.v3 import config as config_mod
from leo_haps_ue_datagen.v3.context import REGISTRY, Context

SCHEMA = 'fixed-haps-per-parameter-v3'
SCENARIOS = ('clear', 'rain', 'storm')
# Intermediates fully contained in haps_csi (= sqrt(beta)[sqrt(K/(K+1)) steering + scatter/sqrt(K+1)]);
# still computed, just not written. Each is T*U*N_A complex64 (30 MB per 300-slot, 50-UE episode).
# LEO->UE intermediates [T,S,U] (0.12 MB per satellite each) are summarized by the saved leo_pathloss_db,
# leo_snr and leo_full_rate_bps; Context(config, seed, scenario, tle, start) recomputes any of them exactly.
NOT_SAVED = ('haps_scatter', 'haps_steering',
             'leo_sin_elevation', 'leo_fspl_db', 'leo_clutter_db', 'leo_gas_db', 'leo_rain_path_km', 'leo_rain_db',
             'leo_cloud_db', 'leo_gain', 'leo_amplitude_gain', 'leo_rx_power_w', 'leo_interference_w')
SUBDIR = {'config': 'config_values/', 'data': '', 'runtime': 'runtime_demo/'}
ASSUMPTIONS = [
    'K sensing targets = K critical UEs (fastest critical UEs of the episode), tracked by the HAPS only; '
    'no LEO sensing. Sensing power is a decision (data stores per-watt SNR and minimum power).',
    'Sensing nominal SNR neglects clutter and self-interference. A sensing target counts as a critical user: '
    'weight w_C and Q_min,C in network QoE/deficit, and its critical status needs both rate and sensing.',
    'Sensing beams are co-channel radar waveforms; each target UE removes its own sensing sequence.',
    'UE classes map to 3GPP 5QIs (TS 23.501 Table 5.7.4-1); only the rate is simulated, PDB/PER are metadata.',
    'LEO TDMA noise-limited, HAPS MU-MIMO, independent FSO backhaul, cross-tier isolation.',
    'Synthetic orbit ignores Earth rotation; TLE optional. Approximate weather and LOS model; '
    'no measured Starlink link budget.',
    'BH RST deterministic model forecast censored by episode boundary; direct UE RST includes future fading '
    'and is evaluation-only.',
    'Runtime demo is a fixed MRT heuristic example and is not included in loader files.',
]


def _save(ep, name, kind, v, meta):
    f = SUBDIR[kind] + f'{name}.npy'
    np.save(ep / f, v)
    meta[{'config': 'config_values', 'data': 'files', 'runtime': 'runtime_demo'}[kind]][name] = \
        dict(shape=list(v.shape), dtype=str(v.dtype), file=f)


def write_episode(ep, c, seed, scenario, tle=None, start=None, runtime=True):
    ep = Path(ep)
    (ep / 'config_values').mkdir(parents=True, exist_ok=True)
    if runtime:
        (ep / 'runtime_demo').mkdir(exist_ok=True)
    ctx = Context(c, seed, scenario, tle, start)
    meta = dict(seed=seed, scenario=scenario,
                orbit_source=f'tle:{Path(tle).name}' if tle else 'synthetic_circular_earth_fixed',
                start_utc=start, axes=dict(T=c.slots, S=c.satellites, U=c.ues, N_A=c.antennas, K=c.sensing_targets),
                files={}, config_values={}, runtime_demo={}, not_saved=list(NOT_SAVED), schema=SCHEMA,
                assumptions=ASSUMPTIONS)
    for r in REGISTRY:
        if (r['kind'] == 'runtime' and not runtime) or r['name'] in NOT_SAVED:
            continue
        _save(ep, r['name'], r['kind'], ctx.get(r['name']), meta)
    (ep / 'config.json').write_text(json.dumps(c.to_json(), indent=2), encoding='utf-8')
    (ep / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    req = ctx['sensing_required_w']
    rep = dict(structural_checks='PASS', slots_checked=c.slots,
               sensing_target_ue=ctx['sensing_target_ue'].tolist(),
               nominal_sensing_feasible_fraction=float(ctx['sensing_feasible'].mean()),
               all_sensing_targets_within_cap_fraction=float(
                   (ctx['sensing_feasible'].all(axis=1) & (req.sum(axis=1) <= c.sensing_power_w)).mean()),
               sensing_required_w_mean=float(req.mean()), sensing_required_w_max=float(req.max()),
               no_available_backhaul_fraction=float((~ctx['bh_available'].any(axis=1)).mean()))
    if runtime:
        rep.update(mean_reward_MRT_smoke_only=float(ctx['reward'].mean()),
                   mean_critical_deficit_MRT_smoke_only=float(ctx['critical_deficit'].mean()),
                   sensing_satisfied_fraction_MRT_smoke_only=float(ctx['sensing_satisfied'].mean()))
    rep['warning'] = ('Structural/heuristic checks only. Radar feasibility is nominal; '
                      'sensing outage is retained rather than hidden.')
    (ep / 'validation_report.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    return rep


def parse_split(text):
    out = {}
    for part in text.split(','):
        name, n = part.split('=')
        if int(n) < 0:
            raise ValueError(f'negative episode count in {part!r}')
        out[name.strip()] = int(n)
    return out


def build(c, out, split, seed=111, tle=None, start=None, runtime=True, overwrite=False, log=print):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{out} is not empty (use --overwrite)')
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(c.to_json(), indent=2), encoding='utf-8')
    episodes, i = [], 0
    for name, n in split.items():
        for k in range(n):
            s, scen = seed + i, SCENARIOS[i % len(SCENARIOS)]
            # TLE runs: consecutive, non-overlapping time windows per episode.
            st = str(np.datetime64(start, 'ms') + np.timedelta64(int(i * c.slots * c.dt_s * 1000), 'ms')) \
                if tle else None
            path = f'{name}/episode_{k:04d}'
            rep = write_episode(out / path, c, s, scen, tle, st, runtime)
            episodes.append(dict(split=name, path=path, seed=s, scenario=scen, slots=c.slots,
                                 orbit_source=f'tle:{Path(tle).name}' if tle else 'synthetic_circular_earth_fixed',
                                 start_utc=st, sensing_feasible_fraction=rep['nominal_sensing_feasible_fraction']))
            log(f'{path}: seed={s} {scen} no_bh={rep["no_available_backhaul_fraction"]:.2f}')
            i += 1
    manifest = dict(schema=SCHEMA, episodes=episodes,
                    note='Episode-level split; no overlapping timestamps in a TLE run; use independent '
                         'catalogs/sites for stronger generalization.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profile', default='research_ku', choices=sorted(config_mod.PROFILES))
    ap.add_argument('--config', help='config JSON (overrides --profile)')
    ap.add_argument('--out', default='output/v3')
    ap.add_argument('--split', default='train=3,validation=1,test=1')
    ap.add_argument('--seed', type=int, default=111, help='episode i uses seed + i')
    ap.add_argument('--slots', type=int)
    ap.add_argument('--ues', type=int)
    ap.add_argument('--satellites', type=int)
    ap.add_argument('--tle', help='TLE/OMM catalog; default synthetic orbits')
    ap.add_argument('--start', help='UTC start of the first episode (required with --tle)')
    ap.add_argument('--no-runtime', action='store_true', help='skip the MRT runtime_demo arrays')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    c = config_mod.load(a.config) if a.config else config_mod.profile(a.profile)
    over = {k: getattr(a, k) for k in ('slots', 'ues', 'satellites') if getattr(a, k)}
    if over:
        c = config_mod.Config(**{**c.to_json(), **over}).validate()
    build(c, a.out, parse_split(a.split), a.seed, a.tle, a.start, not a.no_runtime, a.overwrite)


if __name__ == '__main__':
    main()
