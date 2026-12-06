# leo-haps-ue-datagen

## Generate the episode dataset

**On your own machine** (Linux / macOS, Python ≥ 3.10 64-bit, ~75 GB free disk for all batches):

```bash
git clone https://github.com/vietdai-bk/leo-haps-ue-datagen.git
cd leo-haps-ue-datagen
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261204.txt
```

This writes 11 batches × 100 episodes (880 train / 110 validation / 110 test, ~6.7 GB and ~10–15 min per batch)
to `output/v3_datagen_sband_STARLINK_20261204/batch_00` … `batch_10`. With less disk, run part of it, e.g.
`--batches 0-2` (~20 GB), or write elsewhere with `--out /path/to/disk`. The run checks the free space first and,
if interrupted, the same command resumes at the first unfinished batch. On Windows use `.venv\Scripts\python`.

**On Google Colab:** open
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb)
[`notebooks/run_v3_on_colab.ipynb`](notebooks/run_v3_on_colab.ipynb) and choose Runtime → Run all. Settings are in
the second cell (`TLE`, `SPLIT`, `BATCHES`, `SAVE_TO_DRIVE`). A free Google Drive (15 GB) holds about 3 batches:
set `BATCHES = [0, 1, 2]` when `SAVE_TO_DRIVE = True`.

**Use the data:**

```python
import json
from pathlib import Path
from leo_haps_ue_datagen.v3.dataset_loader import Episode

episodes = {"train": [], "validation": [], "test": []}
for batch in sorted(Path("output").glob("v3_datagen_sband_*/batch_*")):
    for e in json.loads((batch / "manifest.json").read_text())["episodes"]:
        episodes[e["split"]].append(batch / e["path"])

ep = Episode(episodes["train"][0])
ep["leo_snr"]          # full array [T, S, U]
ep.slot(0)             # state of one slot: haps_csi [U, N_A], bh_capacity_bps [S], leo_full_rate_bps [S, U], ...
```

One environment step of AM-PPO–SCA: the agent chooses the backhaul LEO `a` and the UE association `x`, then RZF + SCA
set the HAPS beams and powers ([`v3/rzf_sca.py`](leo_haps_ue_datagen/v3/rzf_sca.py)) and `slot_reward` scores the slot:

```python
from leo_haps_ue_datagen.v3.dataset_loader import slot_reward
from leo_haps_ue_datagen.v3.rzf_sca import solve_slot

o = ep.slot(t)
res, p_sen, info = solve_slot(o, a, x)          # info['path']: 'closed_form' (all demands met) or 'sca'
r, terms = slot_reward(o, a, x, p_sen, res['rate_bps'], prev=(a_prev, x_prev))
```

Array names, units and formulas: [`leo_haps_ue_datagen/v3/PARAMETER_REGISTER.csv`](leo_haps_ue_datagen/v3/PARAMETER_REGISTER.csv);
options: `python -m leo_haps_ue_datagen.v3.batches --help`; details in [Episodes (`v3`)](#episodes-v3).

## About

Simulated data for an integrated **Starlink LEO satellite – HAPS – ground user (UE)** network.

> Only the satellite orbits are real (CelesTrak TLE/OMM, SGP4). Radio, antenna, QoS, mobility and sensing
> parameters are simulation assumptions; they are listed below and stored in each run's metadata.

Two generators share the same orbit, FSO, mobility and RST code:

| Generator | Output | Use it for |
|---|---|---|
| `build_dataset` (tables) | long time series as Parquet/CSV tables: satellite→HAPS (FSO and RF), satellite→UE, HAPS→UE, UEs, sensing targets | link statistics, availability, RST, scalar channel gains |
| `v3` (episodes) | episodes of `.npy` arrays split into train / validation / test: complex HAPS CSI (16×16 array), FSO backhaul, LEO→UE links, UE classes and demand, weather, sensing | per-slot network state with full channel vectors |

## Other commands

```bash
.venv/bin/python -m pytest tests

# tables: 1 h, 1 s step, 50 UEs (~1 GB Parquet); --quick for a 5-minute smoke run
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --out output/run
```

Tables on Colab: [Parquet](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_on_colab.ipynb)
· [CSV](notebooks/run_on_colab_csv.ipynb).

**Orbit files.** `data/` holds two Starlink TLE catalogs from CelesTrak: `STARLINK_20250810.txt` (8,111 satellites)
and `STARLINK_20261204.txt` (10,572 satellites). Satellites whose TLE epoch is more than 3 days from the start time
are rejected, so one file covers about ±2 days around its epoch. To use a newer catalog, download
`https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle` (CelesTrak refuses repeated downloads within
2 hours), save it as `data/STARLINK_<yyyymmdd>.txt` and pass it to `--tle` / set `TLE` in the notebook.

**Episode batches** (`v3.batches`, also used by the notebook). The ±2-day window of the TLE file is cut into
consecutive batches (11 batches of 100 × 300-s episodes, ~6.7 GB each). `--batches` (notebook: `BATCHES`) is `all`,
a list `0,2,5` or a range `0-8`; `--split` (`SPLIT`) sets the episodes per batch. Start times and seeds follow from the
file's epoch and the batch number, so batches and TLE files never overlap. Output goes to
`<out>/v3_<profile>_<TLE name>/batch_XX/` (notebook: Google Drive with `SAVE_TO_DRIVE = True`). The run stops if
the disk is too small, and a rerun skips finished batches.

## Scenario (defaults)

| Component | Default |
|---|---|
| HAPS | stationary at 35.6762°N, 139.6503°E (Tokyo), 20 km |
| UEs | 50 on the ground in a 10 km disc around the HAPS nadir; 3-state Markov mobility (0 / 1–2 / 10–20 m/s), reflected at the edge |
| Satellites | Starlink catalog `data/STARLINK_20250810.txt` (8,111 satellites); ~36 above 30° from the HAPS at any time |
| Time | from 2025-08-10 06:00 UTC, 1 s step |
| Usable link | elevation ≥ 30° (and SNR ≥ threshold) |

## Tables (`build_dataset`)

`sat_haps`, `sat_ue`, `haps_ue`, `ue`, `target`, `haps_target`, `sat_target`, `haps_ue_xgain` (+ `metadata.json`,
`validation.png`), joined on `t_idx`, `sat_id` (NORAD) and `ue_id`. Missing values are NaN, never 0. Long runs are
computed in chunks (`--chunk`, default 600 s), so RAM stays ~1.7 GB for any duration. Options: `--help`.
Every column and formula: [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

## Episodes (`v3`)

Each quantity is one module `leo_haps_ue_datagen/v3/parameters/<kind>/<name>.py`, declared in
`v3/PARAMETER_REGISTER.csv` (symbol, unit, shape, formula, dependencies). Profiles: `datagen_sband` (radio and UE
assumptions of the tables generator), `research_ku`, `repo_2ghz` (`v3/config.py`). Orbits are synthetic unless `--tle`
is given; with `--tle` each episode is the next time window and the satellites seen longest from the HAPS are kept.

```
batch_XX/manifest.json                       episodes, seeds, weather, start times
batch_XX/<split>/episode_XXXX/<name>.npy     one array per parameter (shapes in metadata.json)
                               config_values/ config.json metadata.json validation_report.json
```

A single run without batches: `python -m leo_haps_ue_datagen.v3.build --profile datagen_sband --tle <file>
--start <UTC> --out <dir> --split train=80,validation=10,test=10 --no-runtime`.
`runtime_demo/` (omitted with `--no-runtime`) holds an example evaluation under a simple fixed heuristic.
Check code against the registry: `python leo_haps_ue_datagen/v3/audit_parameters.py --dynamic`.

## Main assumptions

| Item | Value | Source / note |
|---|---|---|
| HAPS–UE | 2 GHz, 20 MHz, 40 dBm, 30 dBi array (~256 elements), NF 5.82 dB | HIBS-like IMT channel; the original report's 600 MHz is unrealistic at 2 GHz |
| Satellite–UE | 2 GHz, 30 MHz, EIRP 78.77 dBm (30 dBi), UE 0 dBi, NF 7 dB | 3GPP TR 38.821 LEO-600 S-band (to verify) |
| Satellite–HAPS RF | 20 GHz, 400 MHz, EIRP 60 dBm, HAPS 40 dBi, NF 2 dB | 3GPP TR 38.821 LEO-600 Ka (to verify); HAPS side assumed |
| Satellite–HAPS FSO | 1550 nm, θ_div 20 µrad, 15 dBm, 1550 MHz, D_r 8 cm, α 0.02 /km, H_st 28 km | σ_Rd = 1 m and responsivity 0.9 A/W of unknown origin |
| Sensing | tables: RCS 1 m², 64 × 10 µs pulses, P_fa 10⁻⁶. v3: K = 2 critical UEs tracked by the HAPS only, 256 pulses, sensing power is a decision (≤ 7 W) | ground clutter not modelled |
| QoS | tables: critical 1 Mbps / 10 ms, normal 5 Mbps / 100 ms (`--qos high`: 10 / 25 Mbps). v3 `datagen_sband`: critical 3 Mbps (5QI 67), important 2 Mbps (5QI 70), normal 1 Mbps (5QI 9) | after 3GPP TS 22.261 / 23.501 |
| Weather (v3) | clear / rain / storm, rain attenuation per ITU-R P.838 | approximate |
