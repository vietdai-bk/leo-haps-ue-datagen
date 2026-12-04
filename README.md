# leo-haps-ue-datagen

**Generate the episode dataset:** open
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb)
[`notebooks/run_v3_on_colab.ipynb`](notebooks/run_v3_on_colab.ipynb) and choose Runtime → Run all.
Settings are in the second cell (`TLE`, `SPLIT`, `BATCHES`, `SAVE_TO_DRIVE`); see *Episode notebook* under [Quick start](#quick-start).

Simulated data for an integrated **Starlink LEO satellite – HAPS – ground user (UE)** network.

> Only the satellite orbits are real (CelesTrak TLE/OMM, SGP4). Radio, antenna, QoS, mobility and sensing
> parameters are simulation assumptions; they are listed below and stored in each run's metadata.

Two generators share the same orbit, FSO, mobility and RST code:

| Generator | Output | Use it for |
|---|---|---|
| `build_dataset` (tables) | long time series as Parquet/CSV tables: satellite→HAPS (FSO and RF), satellite→UE, HAPS→UE, UEs, sensing targets | link statistics, availability, RST, scalar channel gains |
| `v3` (episodes) | episodes of `.npy` arrays split into train / validation / test: complex HAPS CSI (16×16 array), FSO backhaul, LEO→UE links, UE classes and demand, weather, sensing | per-slot network state with full channel vectors |

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests

# tables: 1 h, 1 s step, 50 UEs (~1 GB Parquet); --quick for a 5-minute smoke run
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --out output/run

# episodes on real orbits (~45 MB per 300-s episode with 50 UEs)
.venv/bin/python -m leo_haps_ue_datagen.v3.build --profile datagen_sband \
    --tle data/STARLINK_20261204.txt --start 2026-12-03T06:00:00 \
    --out output/v3 --split train=80,validation=10,test=10 --no-runtime
```

Colab: [tables](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_on_colab.ipynb)
([CSV variant](notebooks/run_on_colab_csv.ipynb)) ·
[episodes](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb).

**Orbit files.** `data/` holds two Starlink TLE catalogs from CelesTrak: `STARLINK_20250810.txt` (8,111 satellites)
and `STARLINK_20261204.txt` (10,572 satellites). Satellites whose TLE epoch is more than 3 days from the start time
are rejected, so one file covers about ±2 days around its epoch. To use a newer catalog, download
`https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle` (CelesTrak refuses repeated downloads within
2 hours), save it as `data/STARLINK_<yyyymmdd>.txt` and pass it to `--tle` / set `TLE` in the notebook.

**Episode notebook.** Set `TLE`, `SPLIT` (episodes per batch) and `BATCHES` in the config cell and run all cells.
The ±2-day window of the TLE file is cut into consecutive batches (11 batches of 100 × 300-s episodes, ~4.6 GB each);
`BATCHES = "all"` runs them all, or give a list such as `[0, 1, 2]`. Start times and seeds follow from the file's
epoch and the batch number, so batches and TLE files never overlap. Output goes to
`output/v3_<profile>_<TLE name>/batch_XX/` (or Google Drive with `SAVE_TO_DRIVE = True`). The notebook stops if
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
output/v3/manifest.json                      episodes, seeds, weather, start times
output/v3/<split>/episode_XXXX/<name>.npy    one array per parameter (shapes in metadata.json)
                              config_values/ config.json metadata.json validation_report.json
```

```python
from leo_haps_ue_datagen.v3.dataset_loader import Episode
ep = Episode("output/v3/train/episode_0000")
ep["leo_snr"]          # full array [T, S, U]
ep.slot(0)             # state of one slot: haps_csi [U, N_A], bh_capacity_bps [S], leo_full_rate_bps [S, U], ...
```

Several runs (notebook batches, other TLE files) are combined by reading their folders together:

```python
import json
from pathlib import Path
episodes = {"train": [], "validation": [], "test": []}
for root in Path("output").glob("v3_datagen_sband_*/batch_*"):
    for e in json.loads((root / "manifest.json").read_text())["episodes"]:
        episodes[e["split"]].append(root / e["path"])
```

`runtime_demo/` (omitted with `--no-runtime`) holds an example evaluation under a simple fixed heuristic.
Check code against the registry: `python leo_haps_ue_datagen/v3/audit_parameters.py --dynamic`.

## Main assumptions

| Item | Value | Source / note |
|---|---|---|
| HAPS–UE | 2 GHz, 20 MHz, 40 dBm, 30 dBi array (~256 elements), NF 5.82 dB | HIBS-like IMT channel; the original report's 600 MHz is unrealistic at 2 GHz |
| Satellite–UE | 2 GHz, 30 MHz, EIRP 78.77 dBm (30 dBi), UE 0 dBi, NF 7 dB | 3GPP TR 38.821 LEO-600 S-band (to verify) |
| Satellite–HAPS RF | 20 GHz, 400 MHz, EIRP 60 dBm, HAPS 40 dBi, NF 2 dB | 3GPP TR 38.821 LEO-600 Ka (to verify); HAPS side assumed |
| Satellite–HAPS FSO | 1550 nm, θ_div 20 µrad, 15 dBm, 1550 MHz, D_r 8 cm, α 0.02 /km, H_st 28 km | σ_Rd = 1 m and responsivity 0.9 A/W of unknown origin |
| Sensing | RCS 1 m², 64 × 10 µs pulses, P_fa 10⁻⁶ | ground clutter not modelled |
| QoS | critical 1 Mbps / 10 ms, normal 5 Mbps / 100 ms (`--qos high`: 10 / 25 Mbps) | after 3GPP TS 22.261 / 23.501 |
| Weather (v3) | clear / rain / storm, rain attenuation per ITU-R P.838 | approximate |
