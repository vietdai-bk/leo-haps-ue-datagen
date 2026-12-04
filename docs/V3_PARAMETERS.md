# v3 episode data: chosen parameters (profile `datagen_sband`)

Values are read from `leo_haps_ue_datagen/v3/config.py` (`PROFILES['datagen_sband']`) and
`leo_haps_ue_datagen/v3/batches.py`. The **Check** column marks choices worth reviewing.
`research_ku` values are given where the two profiles differ.

## 1. Run and orbit

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| TLE file | `data/STARLINK_20261204.txt` | CelesTrak `GROUP=starlink`, 10,572 satellites, median epoch 2026-12-03 15:27 UTC | |
| Time window | median epoch ± 2 days | SGP4 error stays a few km; ≥ 98.6 % of satellites pass the epoch-age check | |
| Max TLE epoch age | 3 days (`max_epoch_age_days`) | satellites with an older/newer epoch are rejected | code choice |
| Batch | 100 episodes (train 80 / validation 10 / test 10) | 11 batches per TLE file, ~4.6 GB each | |
| Episode length `slots` × `dt_s` | 300 × 1 s | consecutive, non-overlapping 5-min windows | |
| Seeds | `<epoch date> × 10000 + batch × 100 + i` | unique per TLE file, batch and episode | |
| Weather scenario | clear → rain → storm, cycled per episode | rain rate 0 / 20 / 60 mm/h × (1 + 0.15·AR(1)) | **no effect in this profile**, see §4 |
| Satellites kept `satellites` | 6 | the 6 satellites seen longest from the HAPS (elevation ≥ 30°) in the episode | |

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
| Bandwidth | 1.55 GHz | ergodic capacity, Gauss–Legendre 256 points | |
| Min capacity `fso_min_bps` | 1 Mbps | backhaul usable above this | |
| Resulting capacity | Gbps range | | **≫ total UE demand: backhaul capacity is almost never the bottleneck** |

## 6. Sensing (fixed passive target, served by the HAPS first)

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Target position | 2 km east of the HAPS nadir | fixed | |
| Reserved power `sensing_power_w` | 7 W (research_ku: 8 W) | taken before any UE; leaves 3 W for communication | |
| Required SNR `sensing_min_snr_db` | 13 dB | needs ≈ 6.87 W, so 7 W is enough | **tables generator uses 21.14 dB** (P_d ≥ 0.9, P_fa = 10⁻⁶) |
| RCS | 1 m² | | |
| Pulses × pulse length | 64 × 10 µs | | |
| Rx gain / NF / extra loss | 30 dBi / 5.82 dB / 0 dB | | |
| P_fa | 10⁻⁶ | | |

## 7. UE classes, demand and QoE

| Parameter | Value | Meaning / source | Check |
|---|---|---|---|
| Class fractions | critical 20 %, important 30 %, normal 50 % | first 3 UEs forced to one of each class | |
| Required rate | 2 / 6 / 10 Mbps × U(0.8, 1.2) (research_ku: 1 / 3 / 5) | 2× the tables generator's 1 / 5 Mbps; constant within an episode | calibrated load |
| Weight ω | 5 / 3 / 1 | priority weight in network QoE | |
| Minimum QoE | 1.0 / 0.8 / 0.6 | deficit = max(0, Q_min − Q) | |
| λ_D / λ_H | 1.0 / 0.05 | penalty weights in `reward` (runtime example only) | |

## 8. Items flagged for review

1. **Weather has no effect** in `datagen_sband`: `rain_k = 0` and `cloud_coeff_db_m2_kg = 0` on LEO→UE, and the code has
   no rain / cloud term on HAPS→UE. Physically the HAPS→UE path does cross the rain and cloud layer (below ~4–5 km),
   but at 2 GHz the loss is only of the order of 0.01–0.1 dB even in heavy rain, far below the 3–6 dB shadowing, so
   the data stays realistic. The clear / rain / storm scenario label is therefore only cosmetic in this profile.
   The FSO LEO→HAPS path is above the weather (HAPS at 20 km).
2. **FSO backhaul is never binding**: Gbps capacity versus a total demand of a few hundred Mbps.
3. **Sensing threshold 13 dB** versus 21.14 dB for the sensing QoS of the tables generator.
4. LEO S-band and Ka-band link budgets follow 3GPP TR 38.821 and are still to be verified against the TR.
5. FSO σ_Rd = 1 m and responsivity 0.9 A/W have no confirmed source.
