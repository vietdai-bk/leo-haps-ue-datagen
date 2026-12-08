# v3 episode data: chosen parameters (profile `datagen_sband`)

Values are read from `leo_haps_ue_datagen/v3/config.py` (`PROFILES['datagen_sband']`) and
`leo_haps_ue_datagen/v3/batches.py`. The **Check** column marks choices worth reviewing.
`research_ku` values are given where the two profiles differ. The paper uses `paper_ku`: see the README for its
differences (Ku-band LEO-UE with weather loss, free-space HAPS-UE, 8 x 8 array, 20 / 13 / 6.5 Mbps).

## 1. Run and orbit

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| TLE file | `data/STARLINK_20261204.txt` | CelesTrak `GROUP=starlink`, 10,572 satellites, median epoch 2026-12-03 15:27 UTC | |
| Time window | median epoch ± 2 days | SGP4 error stays a few km; ≥ 98.6 % of satellites pass the epoch-age check | |
| Max TLE epoch age | 3 days (`max_epoch_age_days`) | satellites with an older/newer epoch are rejected | code choice |
| Batch | 100 episodes (train 80 / validation 10 / test 10) | 11 batches per TLE file, ~6.7 GB each (~67 MB per episode) | |
| Episode length `slots` × `dt_s` | 300 × 1 s | consecutive, non-overlapping 5-min windows | |
| Seeds | `<epoch date> × 10000 + batch × 100 + i` | unique per TLE file, batch and episode | |
| Weather scenario | clear → rain → storm, cycled per episode | rain rate 0 / 20 / 60 mm/h × (1 + 0.15·AR(1)) | **no effect in this profile**, see §4 |
| Satellites kept `satellites` | 40 (research_ku: 6) | the 40 satellites seen longest from the HAPS (elevation ≥ 30°) in the episode, of ~110 that cross 30° in 300 s (~37 at once); ≥ 6–9 and on average ~20 usable backhaul candidates per slot | |
| RST lookahead `rst_lookahead_s` | 240 s | orbit and availability continue 240 s after the episode (≥ longest pass above 30°, ~215 s), so `bh_rst_*` / `leo_rst_*` are not cut at the episode end (0 % censored) | |
| Not saved | 11 LEO→UE intermediates [T,S,U] (`leo_fspl_db`, `leo_gas_db`, `leo_rain_db`, `leo_cloud_db`, `leo_clutter_db`, `leo_rx_power_w`, ...) | listed in `metadata.json` → `not_saved`; their sum `leo_pathloss_db`, `leo_snr`, `leo_full_rate_bps` are saved; `Context(config, seed, scenario, tle, start)` recomputes them exactly | |

## 2. Geometry

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| HAPS position | 35.6762°N, 139.6503°E, 20 km | Tokyo, stationary | |
| Earth model | sphere, R = 6,371 km | TLE positions shifted so look angles match WGS84 | |
| UEs `ues` | 50 (research_ku: 20) | ground, disc of radius 10 km around the HAPS nadir | |
| UE mobility | Markov: 0 / 1–2 / 10–20 m/s | reused from `haps_ue.simulate_ue`, reflected at the edge | |
| Min elevation LEO→UE / backhaul | 30° / 30° | link usable above this | |
| Min elevation HAPS→UE | 10° | always met inside the 10 km disc (≥ 63°) | |
| Nominal LEO altitude | 550 km | used only for synthetic orbits (TLE uses real altitudes) | |

## 3. HAPS → UE access

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Carrier `haps_f_hz` | 2 GHz | S-band, HIBS (WRC-23) | |
| Bandwidth `haps_bw_hz` | 20 MHz (repo_2ghz: 600 MHz) | typical LTE/NR channel for HIBS | |
| Total power `haps_power_w` | 10 W = 40 dBm (research_ku: 100 W) | shared by sensing and all beams | |
| Array `nx × ny` | 16 × 16 = 256, half-wavelength UPA | peak gain `haps_peak_gain_db` 30 dBi | |
| Max streams `max_streams` | 50 (research_ku: 8) | = number of UEs, every UE can get a beam | |
| UE antenna gain | 0 dBi | | |
| Noise figure `haps_nf_db` | 5.82 dB (research_ku: 7 dB) | N = −95.2 dBm in 20 MHz | |
| Rician K `rician_k` | 5 | LoS + scattered CSI | |
| Scatter correlation `scatter_rho` | 0.9 per slot | AR(1) of the scattered part | |
| LoS model | 3GPP TR 38.811 Table 6.6.1-1, `urban` | LoS state AR(1) `los_rho` 0.98 | |
| Shadow fading LoS / NLoS | 3 / 6 dB, AR(1) `shadow_rho` 0.98 | | |
| NLoS clutter loss `clutter_nlos_db` | 20 dB | | |

## 4. LEO → UE direct link

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Carrier `leo_f_hz` | 2 GHz (research_ku: 12 GHz) | 3GPP TR 38.821 LEO-600 S-band | verify against the TR |
| Bandwidth `leo_bw_hz` | 30 MHz | shared by the UEs of one satellite (TDMA) | |
| Tx power / gain | 75.34 W (48.77 dBm), 30 dBi → EIRP 78.77 dBm | TR 38.821 S-band | verify against the TR |
| UE rx gain `ue_leo_rx_gain_db` | 0 dBi (research_ku: 30 dBi) | handheld | |
| Noise figure `leo_nf_db` | 7 dB | | |
| Min SNR `min_leo_snr_db` | 0 dB | link usable above this | |
| Shadowing `leo_shadow_std_db` | 2 dB | | |
| Gas attenuation at zenith | 0.1 dB (research_ku: 0.15 dB) | cosecant law | |
| Rain `rain_k`, `rain_alpha` | **0**, 1.18 (research_ku: 0.024, 1.18) | rain loss = k·R^α·path | **k = 0 → no rain loss**; realistic at 2 GHz, but the clear / rain / storm labels then change nothing |
| Cloud `cloud_coeff_db_m2_kg` | **0** (research_ku: 0.08) | | same as rain |
| Rain height / path factor | 4 km / 0.7 | | |

## 5. LEO → HAPS FSO backhaul

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Wavelength | 1550 nm | | |
| Full divergence `fso_div_rad` | 20 µrad | waist w0 = 2λ/(πθ) | |
| Rx aperture | 8 cm | | |
| Tx power | 15 dBm | | |
| Jitter / receiver offset | 0.3 µrad / 1 m | pointing error (Le et al., IEEE TAES 2023) | σ_Rd = 1 m: source unclear |
| Responsivity / noise | 0.9 A/W / 10⁻⁷ A | | responsivity: source unclear |
| Attenuation / stratosphere height | 0.02 km⁻¹ / 28 km | Beer–Lambert | |
| Bandwidth `fso_bw_hz` (B_s^BH) | 15 MHz (research_ku: 1.55 GHz) | share of the LEO backhaul allocated to this HAPS; ergodic capacity, Gauss–Legendre 256 points | assumption (lowering the optical power instead collapses the SNR) |
| Min capacity `fso_min_bps` | 1 Mbps | backhaul usable above this | |
| Resulting capacity | ~70 / 96 / 125 Mbps (p10 / median / p90), 4–8.7 bit/s/Hz | 35–46 % of the candidates are below the ~90 Mbps demand, the best one per slot is not | the backhaul choice matters |

## 6. Sensing (K critical UEs tracked by the HAPS only)

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Targets `sensing_targets` (K) | 2 | the K fastest critical UEs of the episode (`sensing_target_ue`); the target moves with its UE | |
| Sensing node | HAPS only (monostatic) | no LEO sensing | |
| Sensing power | decision variable, cap `sensing_power_w` = 7 W in total (research_ku: 8 W) | data stores `sensing_snr_per_w` and `sensing_required_w` = Γ / γ̃; the demo gives each feasible target its minimum power, cheapest first | |
| Required SNR `sensing_min_snr_db` | 13 dB | needs ≈ 2.0–2.6 W per target with 256 pulses inside the 10 km disc | **the former tables generator used 21.14 dB** (P_d ≥ 0.9, P_fa = 10⁻⁶) |
| RCS | 1 m² | | |
| Pulses × pulse length | 256 × 10 µs = 2.56 ms dwell (was 64) | raised so that 2 targets fit in the 10 W HAPS budget | assumption |
| Rx gain / NF / extra loss | 30 dBi / 5.82 dB / 0 dB | | |
| P_fa | 10⁻⁶ | | |
| Interference | `sensing_coupling_gain` = \|h_uᴴ a_q\|²/N_A per watt | co-channel radar beams; a target UE removes its own sensing sequence | assumption |
| QoE | Q_q,sen = min(1, γ_q / Γ), weight ω_C, Q_min,C | a sensing target counts as a critical user; it is "critical satisfied" only with both rate and sensing | |

## 7. UE classes, demand and QoE (3GPP-mapped)

| Parameter | Critical | Important | Normal | Meaning / source |
|---|---|---|---|---|
| Users | rescue, medical, ambulances | public safety, government | civilians | |
| 5QI (`fiveqi_c/i/n`) | 67 MC video, GBR | 70 MC data, non-GBR | 9 best effort, non-GBR | TS 23.501 Table 5.7.4-1 (`config.FIVEQI`) |
| PDB / PER | 100 ms / 10⁻³ | 200 ms / 10⁻⁶ | 300 ms / 10⁻⁶ | metadata only (`ue_pdb_ms`, `ue_per`): latency and errors are not simulated |
| Fraction | 20 % | 30 % | 50 % | first K UEs forced critical, UE K important, UE K+1 normal |
| Required rate (datagen_sband) | 3 Mbps | 2 Mbps | 1 Mbps | × U(0.8, 1.2) per UE, constant within an episode; TS 22.261 §7.4: public safety ~3.5 Mbps, satellite pedestrian 1 Mbps (research_ku keeps 1 / 3 / 5 Mbps) |
| Weight ω | 5 | 3 | 1 | priority weight in network QoE |
| Minimum QoE | 1.0 | 0.8 | 0.6 | deficit = max(0, Q_min − Q) |

Total demand with 50 UEs is about 90 Mbps.

### DRL reward (`dataset_loader.slot_reward`, runtime parameter `reward`)

r_t = Q/W − λ_D D/W − λ_C D_C/(N_C+K) − λ_BH H_BH − λ_UE H_UE/U, with W = Σ_u ω_u + K ω_C.

| Term | Meaning | Range | Weight |
|---|---|---|---|
| Q/W (`reward_qoe`) | weighted QoE, Q_u = min(1, r_u/R_u); each sensing target adds ω_C · min(1, γ_q/Γ) | [0, 1] | 1 |
| D/W (`reward_deficit`) | weighted shortfall below Q_min of every user and sensing target | [0, 1] | λ_D = `lambda_deficit` = 1.0 |
| D_C/(N_C+K) (`reward_critical`) | mean critical shortfall: constraint C1 and critical sensing | [0, 1] | λ_C = `lambda_critical` = 2.0 |
| H_BH (`handover_bh`) | backhaul handover (0.5 when switching from or to "no LEO") | {0, 0.5, 1} | λ_BH = `lambda_bh_ho` = 0.1 |
| H_UE/U (`handover_ue`) | fraction of UEs that change serving node | [0, 1] | λ_UE = `lambda_ue_ho` = 0.1 |

One real datagen_sband episode (demo heuristic): reward 0.75–1.0 per slot; one UE in outage costs 0.19 (critical),
0.037 (important), 0.011 (normal); an unserved sensing target 0.19, as a critical user.

## 8. Items flagged for review

1. **Weather has no effect** in `datagen_sband`: `rain_k = 0` and `cloud_coeff_db_m2_kg = 0` on LEO→UE, and the code has
   no rain / cloud term on HAPS→UE. Physically the HAPS→UE path does cross the rain and cloud layer (below ~4–5 km),
   but at 2 GHz the loss is only of the order of 0.01–0.1 dB even in heavy rain, far below the 3–6 dB shadowing, so
   the data stays realistic. The clear / rain / storm scenario label is therefore only cosmetic in this profile.
   The FSO LEO→HAPS path is above the weather (HAPS at 20 km).
2. **FSO backhaul bandwidth is a share, not the terminal rate**: B_BH = 15 MHz is chosen so that the capacity
   (~70–125 Mbps) is comparable to the ~90 Mbps demand; a real optical terminal is Gbps-class.
3. **Sensing threshold 13 dB** versus 21.14 dB for the sensing QoS of the former tables generator.
4. LEO S-band and Ka-band link budgets follow 3GPP TR 38.821 and are still to be verified against the TR.
5. FSO σ_Rd = 1 m and responsivity 0.9 A/W have no confirmed source.
6. **Low load with 3GPP rates**: ~90 Mbps for 50 UEs, so the HAPS and the backhaul are rarely the bottleneck; raise
   the number of UEs or lower the FSO capacity for a harder problem.
7. 5QI characteristics and TS 22.261 rates are from Rel-17 and are still to be checked against the cited release.
