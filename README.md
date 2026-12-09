# leo-haps-ue-datagen

Simulated LEO satellite – HAPS – ground UE network data (`leo_haps_ue_datagen/v3`) and the AM-PPO-SCA agent with its
baselines (`drl/`). Setup and results of the current trial: [`docs/MINI_TRIAL_REPORT.md`](docs/MINI_TRIAL_REPORT.md).

## 1. Install

Linux / macOS, Python ≥ 3.10 64-bit (on Windows use `.venv\Scripts\python`):

```bash
git clone https://github.com/vietdai-bk/leo-haps-ue-datagen.git
cd leo-haps-ue-datagen
python3 -m venv .venv
.venv/bin/pip install -r requirements-drl.txt      # numpy, scipy, sgp4, pymap3d, pytest, skyfield, torch
PYTHONPATH= .venv/bin/python -m pytest tests       # 68 passed in about 1 min
```

`PYTHONPATH=` is only needed where ROS (or another package) adds pytest plugins through `PYTHONPATH`.

## 2. Reproduce the results of the report

One command generates the data, evaluates the rules, trains every method and evaluates all of them on the test split:

```bash
scripts/mini_trial.sh              # 11 parallel workers; WORKERS=4 scripts/mini_trial.sh on a smaller machine
```

It is safe to stop: the same command resumes, skipping the finished steps. What it does:

| Step | Output | Time (11 workers) |
|---|---|---|
| Data: TLE `data/STARLINK_20261206.txt`, profile `paper_ku`, 3 h = 36 episodes × 300 slots (train 24, validation 6, test 6) | `output/mini/v3_paper_ku_STARLINK_20261206_3h/` (~1.5 GB) | a few min |
| Rules on the validation split | `runs/mini/rules_validation.txt` | a few min |
| Training, 120 iterations each: `am_ppo_init`, `am_ppo`, `ppo_init`, `ppo_mask`, `ar_ppo`, `ppo`, `ddpg`, `sac` | `runs/mini/<name>/best.pt`, `log.json`; progress in `runs/mini/<name>.log` | ~15 min per PPO method |
| Test: every rule and every `best.pt` | `runs/mini/test.txt` (table), `runs/mini/test.json` (one row per policy and episode) | a few min |

Read the results in `runs/mini/test.txt`, one line per method; all values are means over slots and test episodes:

| Column | Meaning |
|---|---|
| `reward` | training reward (below), the main comparison column of the report |
| `objective` | (1/U) Σ w_u Q_u, the objective of the optimization problem without penalties |
| `qoe` | weighted QoE Σ w_u Q_u / Σ w_u in [0, 1], with Q_u = min(1, r_u / R_u^req) |
| `critical_ok` | share of critical UEs that reach their required rate (C1) |
| `bh_handover`, `ue_handover` | backhaul LEO changes per slot, share of UEs changing their serving node per slot |
| `sensing_on` | share of sensing targets served |
| `sca` | share of slots that needed the SCA (the others are met in closed form) |
| `reward_clear`, `reward_rain`, `reward_storm` | reward per weather scenario |

Run the steps by hand (same commands as the script):

```bash
P=.venv/bin/python
$P -c "from leo_haps_ue_datagen.v3.batches import run
run('data/STARLINK_20261206.txt', 'output/mini', profile='paper_ku', split='train=24,validation=6,test=6', slots=300, hours=3)"
D=output/mini/v3_paper_ku_STARLINK_20261206_3h
$P -m drl.train eval --data $D --split validation                       # rules only
$P -m drl.train train --data $D --algo am_ppo --init-rule --iterations 120 --eval-every 20 --out runs/mini/am_ppo_init
$P -m drl.train eval --data $D --models runs/mini/*/best.pt --split test --out runs/mini/test.json
```

All options: `python -m drl.train train --help` (learning rate, γ = 0.98, GAE λ = 0.9, PPO clip, `--workers`, ...).

## 3. Methods

One slot is one step ([`drl/env.py`](drl/env.py)): choose the LEO (A), assign the UEs (X), then RZF + SCA set the powers (P).
Reward, with H_BH = 1 when the backhaul LEO changes and H_UE the share of UEs that change their serving node:

`(1/U) sum_u w_u Q_u - lambda_critical * mean critical shortfall - lambda_bh_ho H_BH - lambda_ue_ho H_UE`

| Algorithm | A and X |
|---|---|
| AM-PPO-SCA (proposed) | autoregressive: each UE given A and the UEs assigned before; resource-aware masks |
| PPO-SCA, DDPG-SCA, SAC-SCA | independent choices given the state, no masks; an infeasible choice gives no service |
| Ablations | PPO-SCA with the masks (`ppo_mask`); AM-PPO-SCA without masks (`ar_ppo`) |
| Rules (masked) | HAPS-first or LEO-first with the largest backhaul; enough capacity, then longest remaining service time; keep the LEO until it is lost |

All use the same state, encoders, episodes, RZF + SCA and number of slots per iteration. Validation tries the most likely and sampled actions and keeps the better way
for the test. `paper_ku` uses lambda_critical = 2, lambda_bh_ho = lambda_ue_ho = 0.1.
`--init-rule` (PPO algorithms) first imitates the rule HAPS-first with the largest backhaul, then continues with PPO.

## 4. Larger runs

Train on the full day (288 episodes, ~12 GB) instead of the 3 h trial:

```bash
.venv/bin/python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261206.txt --hours 24 --profile paper_ku \
    --split train=76,validation=10,test=10
D=output/v3_paper_ku_STARLINK_20261206_24h
for a in am_ppo ppo ddpg sac ppo_mask ar_ppo; do .venv/bin/python -m drl.train train --algo $a --data $D --out runs/$a; done
.venv/bin/python -m drl.train eval --data $D --models runs/*/best.pt --split test --out runs/test.json
```

On Colab, run [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) in the session that generated the data.

## 5. Data reference

Simulated data for an integrated **Starlink LEO satellite – HAPS – ground user (UE)** network.

> Only the satellite orbits are real (CelesTrak TLE/OMM, SGP4). Radio, antenna, QoS, mobility and sensing
> parameters are simulation assumptions; they are listed below and stored in each run's metadata.

The generator (`leo_haps_ue_datagen.v3`) writes episodes of `.npy` arrays split into train / validation / test:
complex HAPS CSI (16×16 array), FSO backhaul, LEO→UE links, UE classes and demand, weather and sensing, i.e. the
per-slot network state with full channel vectors.

### Generate the episode dataset (large runs)

**All batches of a TLE file** (~75 GB free disk):

```bash
.venv/bin/python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261204.txt
```

This writes 11 batches × 100 episodes (880 train / 110 validation / 110 test, ~6.7 GB and ~10–15 min per batch)
to `output/v3_datagen_sband_STARLINK_20261204/batch_00` … `batch_10`. With less disk, run part of it, e.g.
`--batches 0-2` (~20 GB), or write elsewhere with `--out /path/to/disk`. The run checks the free space first and,
if interrupted, the same command resumes at the first unfinished batch. On Windows use `.venv\Scripts\python`.

**Only the best day of the TLE file** (24 h centred on its median epoch, where the SGP4 orbits are most accurate; profile `datagen_sband` unless `--profile` is given):

```bash
.venv/bin/python -m leo_haps_ue_datagen.v3.batches --tle data/STARLINK_20261204.txt --hours 24 \
    --split train=76,validation=10,test=10
```

This writes exactly 3 batches × 96 episodes (288 × 300 s, ~19 GB, ~30–45 min) to
`output/v3_datagen_sband_STARLINK_20261204_24h/`, with their own seeds, so it never mixes with the full run.

**On Google Colab:** open
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb)
[`notebooks/run_v3_on_colab.ipynb`](notebooks/run_v3_on_colab.ipynb) and choose Runtime → Run all. The notebook generates the
best day of the TLE file (the `--hours 24` run above, with `--profile paper_ku`), then checks that the 288 episodes cover the 24 h without gaps and
contain no NaN/Inf. Settings are in the second cell (`TLE`, `SAVE_TO_DRIVE`, `DOWNLOAD_ZIP`). The day (~12 GB)
needs a nearly empty free 15 GB Google Drive; after a disconnect, run the generation cell again to resume.
Then, in the same session, [`notebooks/check_v3_data.ipynb`](notebooks/check_v3_data.ipynb) checks the dataset:
structure, time coverage, NaN/Inf, the availability / capacity / RST formulas, physical ranges, per-split
statistics with plots, a visual tour of one episode (UE map, sky plot of the satellites seen from the HAPS,
backhaul capacity and remaining service time per satellite, per-UE links, weather, sensing power) and one slot through
RZF + SCA; it ends with the list of failed checks.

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

### Other commands

```bash
PYTHONPATH= .venv/bin/python -m pytest tests                        # tests (empty PYTHONPATH keeps ROS plugins out)
.venv/bin/python leo_haps_ue_datagen/v3/audit_parameters.py --dynamic  # code vs parameter registry
.venv/bin/python -m leo_haps_ue_datagen.v3.batches --help          # batch options
```

**Orbit files.** `data/` holds three Starlink TLE catalogs from CelesTrak: `STARLINK_20250810.txt` (8,111 satellites),
`STARLINK_20261204.txt` (10,572 satellites) and `STARLINK_20261206.txt` (10,569 satellites, median epoch 2026-12-06 01:19 UTC; the notebook default). Satellites whose TLE epoch is more than 3 days from the start time
are rejected, so one file covers about ±2 days around its epoch. To use a newer catalog, download
`https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle` (CelesTrak refuses repeated downloads within
2 hours), save it as `data/STARLINK_<yyyymmdd>.txt` and pass it to `--tle` / set `TLE` in the notebook.

**Episode batches** (`v3.batches`, also used by the notebook). The ±2-day window of the TLE file is cut into
consecutive batches (11 batches of 100 × 300-s episodes, ~6.7 GB each). `--batches` (notebook: `BATCHES`) is `all`,
a list `0,2,5` or a range `0-8`; `--split` (`SPLIT`) sets the episodes per batch. Start times and seeds follow from the
file's epoch and the batch number, so batches and TLE files never overlap. Output goes to
`<out>/v3_<profile>_<TLE name>/batch_XX/` (notebook: Google Drive with `SAVE_TO_DRIVE = True`). The run stops if
the disk is too small, and a rerun skips finished batches.

### Paper profile `paper_ku`

Follows the AM-PPO-SCA system model; the Colab notebook uses it (`--profile paper_ku` on the command line). Differences
from `datagen_sband` below:

| Item | `paper_ku` |
|---|---|
| LEO-UE | Ku band, 12 GHz, UE terminal 30 dBi, rain and cloud loss (the weather scenarios matter) |
| HAPS-UE | 2 GHz, free-space loss, always line of sight; Rician K = 5 small-scale fading for the MU-MIMO channel |
| HAPS array | 8 x 8, 24 dBi; sensing with 4096 pulses (41 ms dwell), HAPS only |
| Demand | critical / important / normal 20 / 13 / 6.5 Mbps, x U(0.8, 1.2) per UE |

Constraints in the masks and the solver (all profiles): one available LEO per slot (C2), every reachable UE has one node
(C3), shared HAPS power (C5), backhaul capacity (C7, also inside the SCA). If a critical UE on the HAPS would miss its
rate (C1), sensing targets are deferred. LEO EIRP, array size and demand are assumptions, not values from a standard.

### Scenario (profile `datagen_sband`)

| Component | Default |
|---|---|
| HAPS | stationary at 35.6762°N, 139.6503°E (Tokyo), 20 km, 16×16 antenna array |
| UEs | 50 on the ground in a 10 km disc around the HAPS nadir; 3-state Markov mobility (0 / 1–2 / 10–20 m/s), reflected at the edge; classes critical / important / normal (20 / 30 / 50 %) |
| Satellites | Starlink TLE file given with `--tle`; per episode the 40 satellites seen longest above 30° from the HAPS |
| Time | 300-s episodes with 1-s slots, consecutive windows within ±2 days of the TLE epoch |

### Episodes (`v3`)

Each quantity is one module `leo_haps_ue_datagen/v3/parameters/<kind>/<name>.py`, declared in
`v3/PARAMETER_REGISTER.csv` (symbol, unit, shape, formula, dependencies). Profiles: `datagen_sband` (S-band radio and UE
assumptions), `research_ku`, `repo_2ghz` (`v3/config.py`). Orbits are synthetic unless `--tle`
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

### Main assumptions

| Item | Value | Source / note |
|---|---|---|
| HAPS–UE | 2 GHz, 20 MHz, 40 dBm, 30 dBi array (~256 elements), NF 5.82 dB | HIBS-like IMT channel; the original report's 600 MHz is unrealistic at 2 GHz |
| Satellite–UE | 2 GHz, 30 MHz, EIRP 78.77 dBm (30 dBi), UE 0 dBi, NF 7 dB | 3GPP TR 38.821 LEO-600 S-band (to verify) |
| Satellite–HAPS RF | 20 GHz, 400 MHz, EIRP 60 dBm, HAPS 40 dBi, NF 2 dB | 3GPP TR 38.821 LEO-600 Ka (to verify); HAPS side assumed |
| Satellite–HAPS FSO | 1550 nm, θ_div 20 µrad, 15 dBm, 1550 MHz, D_r 8 cm, α 0.02 /km, H_st 28 km | σ_Rd = 1 m and responsivity 0.9 A/W of unknown origin |
| Sensing | K = 2 critical UEs tracked by the HAPS only, 256 pulses, sensing power is a decision (≤ 7 W) | ground clutter not modelled |
| QoS | `datagen_sband`: critical 3 Mbps (5QI 67), important 2 Mbps (5QI 70), normal 1 Mbps (5QI 9) | after 3GPP TS 22.261 / 23.501 |
| Weather | clear / rain / storm, rain attenuation per ITU-R P.838 | approximate |
