"""Generate the v3 episodes of one Starlink TLE file, batch by batch (used by the CLI and the Colab notebook).

  python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261204.txt
  python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261204.txt --batches 0-8 --out /data/v3

The window of +-2 days around the file's median epoch is cut into consecutive batches of SPLIT episodes.
Batch b starts b * (episodes * slots) seconds into the window and uses seeds from <epoch date> * 10000 + b * episodes,
so batches and TLE files never overlap. Output: <out>/v3_<profile>_<TLE name>/batch_XX/. Finished batches
(manifest.json present) are skipped, an unfinished one is rebuilt.
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from leo_haps_ue_datagen import orbit
from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.build import build, parse_split

WINDOW = np.timedelta64(2, 'D')  # each side of the epoch: >98 % of satellites pass the 3-day epoch check


def run(tle, out='output', profile='datagen_sband', split='train=80,validation=10,test=10', slots=300,
        batches='all', log=print):
    catalog = orbit.load_catalog(str(tle))
    if not all(sat.name.startswith('STARLINK') for sat in catalog):
        raise ValueError(f'{tle} is not a Starlink catalog')
    epoch = np.sort([sat.epoch for sat in catalog])[len(catalog) // 2].astype('datetime64[s]')

    c = config.profile(profile, slots=slots)
    split = parse_split(split)
    n = sum(split.values())
    max_batches = int(2 * WINDOW / np.timedelta64(n * slots, 's'))
    batches = list(range(max_batches)) if batches == 'all' else list(batches)
    if not all(0 <= b < max_batches for b in batches):
        raise ValueError(f'{Path(tle).name} covers only batches 0 .. {max_batches - 1}')

    base_seed = int(str(epoch.astype('datetime64[D]')).replace('-', '')) * 10000
    root = Path(out) / f'v3_{profile}_{Path(tle).stem}'
    root.mkdir(parents=True, exist_ok=True)
    todo = [b for b in batches if not (root / f'batch_{b:02d}' / 'manifest.json').exists()]

    # haps_csi (complex64) + ~6 saved LEO->UE [T,S,U] float64 arrays, + 20 % for the rest
    need_gb = len(todo) * n * slots * c.ues * (c.antennas * 8 + c.satellites * 6 * 8) * 1.2 / 1e9
    free_gb = shutil.disk_usage(root).free / 1e9
    log(f'TLE:     {tle} ({len(catalog)} satellites, median epoch {epoch})')
    log(f'batches: {len(todo)} to run of {batches}, {n} episodes each')
    log(f'output:  {root} (~{need_gb:.1f} GB needed, {free_gb:.1f} GB free)')
    if need_gb > free_gb:
        raise OSError('not enough disk space: run fewer batches (--batches / BATCHES) or use another --out')

    for b in todo:
        start = str(epoch - WINDOW + np.timedelta64(b * n * slots, 's'))
        seed = base_seed + b * n
        t0 = time.time()
        log(f'batch {b:02d}: {n} episodes from {start}, seed {seed}')
        build(c, root / f'batch_{b:02d}', split, seed=seed, tle=str(tle), start=start, runtime=False,
              overwrite=True, log=lambda msg: log(f'  batch {b:02d} {msg} ({time.time() - t0:.0f} s)'))
        log(f'batch {b:02d}: done in {time.time() - t0:.0f} s')
    return root, batches


def parse_batches(text):
    """'all', '3', '0,2,5' or '0-8' (inclusive)."""
    if text == 'all':
        return 'all'
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out += range(int(lo), int(hi or lo) + 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tle', required=True, help='Starlink TLE file, e.g. data/STARLINK_20261204.txt')
    ap.add_argument('--out', default='output')
    ap.add_argument('--profile', default='datagen_sband', choices=sorted(config.PROFILES))
    ap.add_argument('--split', default='train=80,validation=10,test=10', help='episodes per batch')
    ap.add_argument('--slots', type=int, default=300)
    ap.add_argument('--batches', default='all', help="'all', '0,2,5' or '0-8'")
    a = ap.parse_args(argv)
    run(a.tle, a.out, a.profile, a.split, a.slots, parse_batches(a.batches))


if __name__ == '__main__':
    main()
