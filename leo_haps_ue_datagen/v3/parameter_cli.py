"""Evaluate one v3 parameter from the command line (each parameters/<kind>/<name>.py calls main()).

  python leo_haps_ue_datagen/v3/parameters/data/bh_capacity_bps.py --profile repo_2ghz --scenario rain --out x.npy
"""
import argparse

import numpy as np


def main(kind, name, argv=None):
    from leo_haps_ue_datagen.v3 import config
    from leo_haps_ue_datagen.v3.context import BY_NAME, Context
    if BY_NAME[name]['kind'] != kind:
        raise SystemExit(f'{name} is registered as {BY_NAME[name]["kind"]}, not {kind}')
    ap = argparse.ArgumentParser(description=f'{kind}/{name}: {BY_NAME[name]["formula"]}')
    ap.add_argument('--profile', default='research_ku', choices=sorted(config.PROFILES))
    ap.add_argument('--config', help='config JSON (overrides --profile)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--scenario', default='clear', choices=('clear', 'rain', 'storm'))
    ap.add_argument('--slots', type=int)
    ap.add_argument('--tle')
    ap.add_argument('--start')
    ap.add_argument('--out', help='save the value to this .npy file')
    a = ap.parse_args(argv)
    c = config.load(a.config) if a.config else config.profile(a.profile)
    if a.slots:
        c = config.Config(**{**c.to_json(), 'slots': a.slots}).validate()
    v = Context(c, a.seed, a.scenario, a.tle, a.start).get(name)
    print(f'{name} [{BY_NAME[name]["unit"]}] shape={v.shape} dtype={v.dtype}')
    if v.dtype.kind in 'biufc' and v.size:
        x = np.abs(v) if v.dtype.kind == 'c' else v.astype(float)
        print(f'min={x.min():.6g} mean={x.mean():.6g} max={x.max():.6g}')
    else:
        print(v)
    if a.out:
        np.save(a.out, v)
