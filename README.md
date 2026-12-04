# leo-haps-ue-datagen

Time-series data generator for an integrated **Starlink LEO satellite – HAPS – user equipment (UE)** network.
The data supports research on resource allocation (power and bandwidth), QoS-aware scheduling
and handover in space–air–ground integrated networks (SAGIN).

> **Only the satellite orbits are real data** (CelesTrak TLE/OMM, propagated with SGP4).
> Every other parameter (radio, antennas, QoS, UE mobility, ISAC) is a **simulation assumption**.
> The assumptions are listed below and written to `metadata.json` on every run.

## What the repo generates

For every time step (1 s by default) the repo computes:

| Group | Content |
|---|---|
| **Satellite orbits** | position, velocity (ECEF), range, elevation and azimuth of every Starlink satellite relative to the HAPS and to each UE |
| **Users (UE)** | trajectories from a **Markov chain** (stationary / pedestrian / vehicle), a **Critical / Normal** label and a QoS profile (latency, minimum rate, reliability, priority) |
| **Channels** | SNR, channel gain, noise power, bandwidth, maximum transmit power and capacity of 3 link types: satellite → HAPS (**both FSO and RF** are stored), satellite → UE and HAPS → UE |
| **ISAC** | separate sensing **targets** (passive objects with a QoS: $P_d$ ≥ 0.9, range error ≤ 1 m, 100 ms revisit): sensing SNR, detection probability, CRLB, and the **dwell / duty** needed to meet the QoS. HAPS monostatic and satellite → HAPS bistatic |
| **Remaining Service Time (RST)** | how much longer a satellite can keep serving the HAPS / each UE, with a flag for runs cut off at the end of the simulation window (censored) |
| **Availability** | distinguishes *geometrically visible* (elevation ≥ 0°) from *usable* (elevation ≥ 30°, SNR ≥ threshold) |

The data contains every input needed to recompute the outcome of a power / bandwidth allocation algorithm
(SNR at any power, SINR under interference, rate, QoS and backhaul constraints). See section 6 of
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

## Scenario: HAPS, UE and satellite placement

```
             Starlink satellites (~350–560 km, ~8,100 real satellites)
                ✦        ✦            ✦         ✦
                  \      |  FSO / RF  |        /
                   \     | (backhaul) |       /    direct RF
                    \    v            v      /     (Sat -> UE)
                         ■  HAPS (20 km, stationary)
                        /|\
              RF (HAPS -> UE) + ISAC
                      /  |  \
        ── ● ── ▲ ── ■ ──┼── ● ── ▲ ──  ground, disc of radius 10 km
              UEs move as a Markov chain
```

| Component | Default position / configuration |
|---|---|
| **HAPS** | stationary at **35.6762°N, 139.6503°E** (Tokyo), altitude **20 km**. Change with `haps=dict(lat, lon, alt_m)` |
| **UE** | **50 UEs** on the ground (altitude 0 m), uniformly distributed in a **disc of radius 10 km** around the HAPS nadir. **20 % Critical**, 80 % Normal. 3-state Markov mobility (0, 1–2, 10–20 m/s); UEs are reflected at the boundary. Seeded for reproducibility |
| **Satellites** | the full Starlink constellation in `data/STARLINK_20250810.txt` (8,111 satellites, epoch 2025-08-10; 8,110 pass the checks). Most are at 540–560 km, a small share in a ~350 km shell. Satellites with an epoch more than 3 days off, SGP4 errors or no longer in LEO are rejected |
| **Time** | starts **2025-08-10 06:00 UTC** (a few hours after the TLE epoch, so SGP4 error is small), lasts **1 hour**, step **1 s** |
| **Link threshold** | elevation **≥ 30°** for both the HAPS and the UEs |

With the default configuration about **25–46 satellites** (about 36 on average) are above 30° elevation from the HAPS at any second.
Satellite–HAPS range goes from about 300 km (low-shell satellite near zenith) to about 1,000 km (30° elevation). Each usable pass lasts from a few seconds to about 4 minutes.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# smoke test: 5 simulated minutes, 10 UEs, a few seconds
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --quick --out output/quick

# default scenario: 1 hour, 1 s step, 50 UEs (about 1 GB Parquet, ~1 minute)
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --out output/run

# 1 day: computed in 10-minute chunks, RAM stays ~1.7 GB (about 25 minutes, ~27 GB Parquet)
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --duration 86400 --out output/day

# run the tests
.venv/bin/python -m pytest tests
```

**Google Colab:** open [`notebooks/run_on_colab.ipynb`](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_on_colab.ipynb) and run all cells.
The notebook installs the dependencies, runs the tests, generates data (quick and full runs), previews the data, shows animations
(sky view from the HAPS, UE movement, 3D orbits, availability timeline), then saves the results to Drive or downloads them as a zip.

Need **CSV** files (for Excel) instead of Parquet? Use [`notebooks/run_on_colab_csv.ipynb`](notebooks/run_on_colab_csv.ipynb). It is identical to the notebook above except for the output format. CSV is about 3.7 times larger: about 4.3 GB for the default run versus 1.2 GB of Parquet.

**Command-line options:**

| Option | Meaning |
|---|---|
| `--orbit` | TLE (`.txt`) or OMM (`.json`) file |
| `--start` | start time, UTC, ISO 8601 |
| `--duration` | duration [s] |
| `--n-ue` | number of UEs |
| `--n-target` | number of sensing targets (default 10) |
| `--seed` | random seed |
| `--qos` | `default` or `high`. The `high` preset is a heavy load: total demand (about 1.1 Gbps with 50 UEs) is about 73 % of the HAPS access capacity. Only `min_rate_bps` changes: critical 10 Mbps, normal 25 Mbps |
| `--no-xgain` | do not generate the `haps_ue_xgain` interference table |
| `--episodes` | N > 1: generate N episodes into `OUT/ep_000`, …; episode i uses seed + i and starts i × duration later. Keep N × duration within 3 days of the TLE epoch |
| `--fmt` | `parquet` or `csv` |
| `--chunk` | seconds per chunk (default 600; `0` = no chunking) |
| `--out` | output folder |
| `--quick` | run the smoke test |

The command exits with code 1 if any validation check fails.

**Using newer orbits:** download an OMM snapshot and pass it to `--orbit`. Pick a `--start` no more than 3 days from the epoch.
CelesTrak updates the data only every 2 hours and refuses repeated downloads within that window.

```bash
curl -o data/starlink_$(date -u +%Y%m%dT%H%M%SZ).json \
  "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=JSON"
```

## Output data

| File | One row per | Main content |
|---|---|---|
| `sat_haps.parquet` | (satellite, t), elevation seen from the HAPS ≥ 20° | satellite position and velocity, HAPS position, range, elevation / azimuth, `geometric_visible`, `available`, RST, **FSO** backhaul (`fso_capacity_bps`, `fso_mean_snr_dB`, `fso_gamma_max_dB`) and **RF** backhaul (`rf_snr_dB`, `rf_capacity_bps`, `rf_channel_gain`, `rf_noise_power_dBm`, `rf_bandwidth_hz`, `rf_p_max_dBm`) |
| `sat_ue.parquet` | (satellite, UE, t), elevation seen from the UE ≥ 20° | range, elevation, `snr_sat_ue_dB`, `channel_gain`, `noise_power_dBm`, `bandwidth_hz`, `p_max_dBm`, `capacity_bps`, `available`, RST |
| `haps_ue.parquet` | (UE, t) | range, elevation, `snr_haps_ue_dB`, power-allocation inputs, `capacity_bps` |
| `ue.parquet` | (UE, t) | trajectory (ENU and lat/lon), velocity, mobility state, `user_type`, QoS |
| `target.parquet` | (target, t) | sensing target trajectory, `rcs_m2`, sensing QoS (`pd_min`, `range_err_max_m`, `revisit_s`, `priority`) |
| `haps_target.parquet` | (target, t) | monostatic ISAC: `isac_snr_dB`, `isac_pd`, `isac_range_crlb_m`, `dwell_req_s`, `duty`, `sensing_feasible` |
| `sat_target.parquet` | (satellite, target, t), elevation seen from the target ≥ 20° | bistatic ISAC, same columns as above |
| `haps_ue_xgain.parquet` | (t, receiving UE, beam aimed at UE j) | interference gain between HAPS beams (3GPP TR 38.811 antenna pattern), for SINR and power allocation |
| `metadata.json` | – | configuration, seed, orbit file and SHA-256, rejected satellites, presets, units, assumptions, validation results |
| `validation.png` | – | number of usable satellites, satellite–HAPS range, SNR, RST, UE trajectories, SNR distribution per UE type |

- Join the tables on `t_idx` / `timestamp`, `sat_id` (NORAD number) and `ue_id`.
- **Per-column description, formulas (LaTeX) and how to derive quantities that are not stored**: [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).
- Units: m, m/s, degrees, dB, dBm, bit/s, Hz, s. Times are UTC.
- Missing values are **NaN, never 0**:
  - RST is NaN when not serving or when censored;
  - FSO columns are NaN when the elevation is below the threshold.
- `rst_status`:
  - `0`: not serving;
  - `1`: serving, `rst_*_s` exact to one time step;
  - `2`: censored, still serving at the end of the window; `rst_lb_s` is a lower bound.
- SNR columns are computed at `p_max_dBm`, the **total** power of the transmitter, i.e. an upper bound when a single UE uses all of it. For any power p: SNR = p · `channel_gain` / noise.
- Frequency plan (assumption): HAPS beams and direct satellite beams share the S-band channel. Compute SINR as in section 6 of [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).
- Both satellite tables only store rows with elevation ≥ 20° (`row_min_elev_deg`). This range is complete, with no
  satellite missing (checked against skyfield). The availability threshold is 30°.

**Long runs with limited RAM.** The time axis is split into chunks of `chunk_s` (600 s by default). Each chunk is computed,
validated and appended to the files, so RAM depends only on the chunk size, not on the total duration
(50 UEs: about 1.7 GB with 10-minute chunks, about 4.4 GB with 30-minute chunks). Each chunk is extended by a look-ahead of
`lookahead_s` (600 s by default, longer than the longest pass of about 4 minutes) so that RST is not cut wrongly at chunk boundaries.
If the look-ahead is too short, the program raises an error instead of writing wrong data. Chunked output is **row-for-row identical**
to a single-pass run (covered by a test). With several chunks, `validation.png` only plots the first chunk.
Size grows with duration × number of UEs: about 1.1 GB Parquet (or ~4 GB CSV) per hour × 50 UEs.

## Code layout

| Module | Content |
|---|---|
| `orbit.py` | reads and checks TLE/OMM (epoch age, SGP4 errors, LEO altitude, duplicate IDs); SGP4 → TEME → ECEF via GMST (Vallado et al. 2006); ECEF velocity; two-stage pass search (coarse filter, then fine computation) |
| `visibility.py` | TLE reader, GMST, and the legacy visibility format `(name, elev, vt, slant, cfso, ENU)` of the original project |
| `haps_ue.py` | HAPS; Markov UE mobility with random-walk heading and boundary reflection; Critical / Normal QoS profiles |
| `rf_link.py` | link budget, FSPL, atmospheric loss (cosecant law), Al-Hourani LoS probability (HAPS–UE), shadowing, Rician fading, SINR, Shannon capacity |
| `fso_sat_haps.py` | satellite → HAPS FSO: Beer–Lambert stratospheric loss, pointing-error model (Le et al., IEEE TAES 2023), ergodic capacity via an exact change of variables (no NaN), mean SNR |
| `isac.py` | radar equation: HAPS monostatic (R⁴) and satellite → HAPS bistatic (Rt²Rr²); Swerling 1 / Albersheim P_d; range CRLB; sensing QoS → dwell / duty |
| `rst.py` | RST with censoring; visible versus usable; supports moving UEs |
| `build_dataset.py` | assembles the data, validation, plots, command line |
| `viz.py` | animated sky view from the HAPS, UE movement, 3D orbits (plotly), availability timeline. `greedy_selection` is a satellite-selection policy **for illustration only** |
| `v3/` | **episode generator for DRL / SCA** (see below) |

## v3: episodes for DRL / SCA (`leo_haps_ue_datagen/v3/`)

Each quantity is its own module `v3/parameters/<kind>/<name>.py` (225 modules: `config`, `data`, `runtime`),
declared in `v3/parameter_registry.json` (symbol, unit, shape, formula, dependencies). `v3/context.py` evaluates them
lazily along the dependency graph with stable seeding. Compared with the tables above, v3 adds: 16×16 UPA beamforming (complex CSI),
3 UE classes (critical / important / normal) with QoE weights, clear / rain / storm weather, sensing power reserved at the HAPS,
and reward = QoE − λ_D·deficit − λ_H·handover. The FSO, RST and UE mobility models reuse this repo's code.

```bash
# synthetic orbits (default); profiles: research_ku | repo_2ghz | datagen_sband (v2 radio/UE assumptions, see config.py)
python -m leo_haps_ue_datagen.v3.build --profile research_ku --out output/v3 --split train=30,validation=5,test=5
# real Starlink orbits: each episode is the next time window; the S satellites seen longest by the HAPS are kept
python -m leo_haps_ue_datagen.v3.build --tle data/STARLINK_20250810.txt --start 2025-08-10T06:00:00 --out output/v3_tle
# a single parameter
python leo_haps_ue_datagen/v3/parameters/data/bh_capacity_bps.py --profile repo_2ghz --scenario rain
# check the code against the registry (+ perturbation of every config field)
python leo_haps_ue_datagen/v3/audit_parameters.py --dynamic
```

Per-episode output: `<data parameter>.npy`, `config_values/`, `runtime_demo/`, `config.json`, `metadata.json`,
`validation_report.json`; the root holds `manifest.json`. Read it back with `v3.dataset_loader.Episode(path).slot(t)`.
On Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb) [`notebooks/run_v3_on_colab.ipynb`](notebooks/run_v3_on_colab.ipynb): fetches the code, runs the checks, generates the data (default profile `datagen_sband`, TLE orbits, 100 episodes ≈ 4.5 GB), optionally straight to Google Drive.
**`runtime_demo/` is an MRT heuristic (strongest LEO backhaul, HAPS first, equal power), not labels.**
The A/X/W actions must come from an actor or SCA; `mask_a` / `mask_x` give the valid actions.

## Main assumptions (defaults)

| Item | Value | Source / note |
|---|---|---|
| HAPS–UE | 2 GHz, **20 MHz**, 40 dBm, HAPS array 30 dBi, NF 5.82 dB → N = −95.2 dBm | 20 MHz: typical LTE/NR channel for a HAPS acting as an IMT base station (HIBS, WRC-23) in the sub-2.7 GHz bands; the original report used 600 MHz, which is unrealistic at 2 GHz. 30 dBi corresponds to an array of about 256 elements |
| Satellite–UE | 2 GHz, 30 MHz, EIRP 78.77 dBm (30 dBi), UE 0 dBi, NF 7 dB | 3GPP TR 38.821 LEO-600 S-band; **to be checked against the TR** |
| Satellite–HAPS (RF) | 20 GHz, 400 MHz, EIRP 60 dBm (P_tx 21.5 dBm, 38.5 dBi), HAPS receive 40 dBi, NF 2 dB → 1.1–2.2 Gbps | satellite side from 3GPP TR 38.821 LEO-600 Ka (**to be checked against the TR**); HAPS side assumed |
| Satellite–HAPS (FSO) | λ = 1550 nm, θ_div = 20 µrad, P_t = 15 dBm, B = 1550 MHz, D_r = 8 cm, α = 0.02 /km, H_st = 28 km | σ_Rd = 1 m and responsivity 0.9 A/W **of unknown origin** |
| ISAC | 10 targets, RCS 1 m², reference dwell N_p = 64 × T_p = 10 µs, P_fa = 10⁻⁶. QoS: P_d ≥ 0.9, CRLB ≤ 1 m, 100 ms revisit (required SNR 21.14 dB). Feasible when duty ≤ 1 | assumption; ground clutter not modelled. Bistatic is infeasible with RCS 1 m² |
| UE mobility | speeds 0 / 1–2 / 10–20 m/s; transition matrix `haps_ue.DEFAULT_P` | for a 1 s step |
| QoS | Critical: 10 ms, 1 Mbps, 99.999 %, priority 1. Normal: 100 ms, 5 Mbps, 99 %, priority 5. `high` preset: 10 / 25 Mbps | after 3GPP TS 22.261 / 23.501; the `high` preset is an assumption |
| Interference | HAPS multibeam, full frequency reuse, 30 dBi Bessel pattern, −30 dB side-lobe floor; satellites share the channel | assumption |
