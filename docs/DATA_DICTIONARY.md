## 0. General conventions

| Convention | Value |
|---|---|
| Time | `timestamp`: UTC, ms resolution. `t_idx`: step index, $t = t_0 + \texttt{t\_idx}\cdot\Delta t$ (default $\Delta t = 1$ s) |
| Distance | m |
| Velocity | m/s |
| Angles | degrees |
| Power | dBm |
| SNR | dB |
| Capacity | bit/s |
| Bandwidth | Hz |
| RST | s |
| Coordinate frames | **ECEF** (WGS84, origin at the Earth's centre) for satellites and the HAPS. **Local ENU** (East–North–Up) with origin at the HAPS nadir on the ground (altitude 0 m) for UEs |
| Elevation / azimuth | elevation relative to the WGS84 ellipsoid tangent plane at the observer. Azimuth measured clockwise from North |
| Missing values | **NaN**, never 0 |
| `sat_id` | satellite NORAD number |
| `ue_id` | $0,\ldots,N_{UE}-1$ |
| `target_id` | $0,\ldots,N_{target}-1$ (sensing target, separate from `ue_id`) |
| Join keys | `t_idx` (or `timestamp`) + `sat_id` and/or `ue_id` / `target_id` |

### Constants and presets used in the formulas

| Symbol | HAPS→UE (`HAPS_UE`) | Sat→UE (`SAT_UE`) | Sat→HAPS RF (`SAT_HAPS_RF`) |
|---|---|---|---|
| $f$ | 2 GHz | 2 GHz | 20 GHz |
| $B$ | 20 MHz | 30 MHz | 400 MHz |
| $P_{tx}$ (= `p_max_dBm`) | 40 dBm | 48.77 dBm (EIRP 78.77 dBm − 30 dBi) | 21.52 dBm (EIRP 60 dBm − 38.5 dBi; TR 38.821 LEO-600 Ka, 4 dBW/MHz) |
| $G_{tx}$ / $G_{rx}$ | 30 / 0 dBi | 30 / 0 dBi | 38.5 / 40 dBi |
| $NF$ | 5.82 dB (from the original report: $N = -80.4$ dBm at 600 MHz) | 7 dB | 2 dB |
| $A_{zen}$ (zenith atmospheric loss) | 0 dB | 0.1 dB | 0 dB |
| LoS parameters $(a, b, \xi_{LoS}, \xi_{NLoS})$ | 9.61, 0.16, 1 dB, 20 dB | – | – |

$c = 299\,792\,458$ m/s, $k_B = 1.380649\times10^{-23}$ J/K, $T_0 = 290$ K.

---

## 1. Table `sat_haps.parquet`: satellite → HAPS

**One row** = one (satellite, time) pair where the satellite elevation seen from the HAPS is $\ge 20^\circ$
(`row_min_elev_deg`). This row set is **complete**: checked against skyfield, nothing missing, nothing extra,
and independent of how the time axis is chunked.

| Column | Type | Unit | Meaning and computation |
|---|---|---|---|
| `t_idx` | int | – | time-step index |
| `timestamp` | timestamp | UTC | time |
| `sat_id` | int | – | NORAD ID |
| `sat_x`, `sat_y`, `sat_z` | float | m | satellite position in ECEF, $\mathbf r_{ECEF} = R_3(\theta_{GMST})\,\mathbf r_{TEME}$ (section 5.0) |
| `sat_vx`, `sat_vy`, `sat_vz` | float | m/s | velocity in ECEF (relative to the rotating Earth), $\mathbf v_{ECEF} = R_3(\theta_{GMST})\,\mathbf v_{TEME} - \boldsymbol\omega_E \times \mathbf r_{ECEF}$ |
| `haps_x`, `haps_y`, `haps_z` | float | m | HAPS position in ECEF, converted from (lat, lon, alt) on WGS84. Constant over time because the HAPS is stationary |
| `sat_haps_distance_m` | float | m | $d = \lVert \mathbf r_{sat} - \mathbf r_{HAPS} \rVert$ (slant range) |
| `elev_deg` | float | deg | elevation $\varepsilon$ of the satellite seen from the HAPS (section 5.0) |
| `az_deg` | float | deg | azimuth (`pymap3d.ecef2aer`) |
| `geometric_visible` | bool | – | $\varepsilon \ge 0^\circ$. Always True in this table |
| `available` | bool | – | **usable link**: $\varepsilon \ge 30^\circ$ (`elev_min_haps_deg`). No SNR condition |
| `rst_sat_haps_s` | float | s | **RST**: remaining time of the current contiguous `available` interval (section 5.6). NaN when `rst_status` $\neq 1$ |
| `rst_status` | int8 | – | 0 = not serving, 1 = serving with known exit time, 2 = censored (still serving at the end of the window) |
| `rst_lb_s` | float | s | lower bound of the RST. Equals `rst_sat_haps_s` when `rst_status` = 1; $t_{last} + \Delta t - t$ when = 2; NaN when = 0 |
| `fso_capacity_bps` | float | bit/s | ergodic capacity $C_{FSO}$ of the FSO link (section 5.3). **NaN when `available` = False** |
| `fso_mean_snr_dB` | float | dB | $10\log_{10}\mathbb E[\gamma]$, with $\mathbb E[\gamma] = \gamma_{max}\,\phi^2/(\phi^2+2)$. NaN when not available |
| `fso_gamma_max_dB` | float | dB | $10\log_{10}\gamma_{max}$, the maximum instantaneous FSO SNR (section 5.3). NaN when not available |
| `rf_snr_dB` | float | dB | SNR if **Ka-band RF** is used instead of FSO: link budget (section 5.1) with preset `SAT_HAPS_RF`, at power `rf_p_max_dBm` |
| `rf_capacity_bps` | float | bit/s | $B\log_2\!\left(1 + 10^{\mathrm{SNR_{dB}}/10}\right)$ |
| `rf_channel_gain` | float | linear | $g = G_{tx}G_{rx}/L_{total}$ (section 5.1) |
| `rf_noise_power_dBm` | float | dBm | $-174 + 10\log_{10}B + NF = -85.98$ dBm |
| `rf_bandwidth_hz` | float | Hz | $4\times10^{8}$ |
| `rf_p_max_dBm` | float | dBm | 21.52 |

The `rf_*` columns are given for **every row**, including when `available` = False, so users can choose their own threshold.

---

## 2. Table `sat_ue.parquet`: satellite → UE (direct access)

**One row** = one (satellite, UE, time) tuple where the satellite elevation seen from the UE is $\ge 20^\circ$
(`row_min_elev_deg`).

| Column | Type | Unit | Meaning and computation |
|---|---|---|---|
| `t_idx`, `timestamp`, `sat_id`, `ue_id` | | | keys |
| `user_type` | str | – | `critical` or `normal`, from table `ue` |
| `sat_ue_distance_m` | float | m | $\lVert \mathbf r_{sat}(t) - \mathbf r_{UE}(t) \rVert$. **UEs move**: $\mathbf r_{UE}$ is taken at exactly $t$, with the UE at altitude 0 m on WGS84 |
| `elev_deg` | float | deg | elevation $\varepsilon$ of the satellite seen from the UE, using the WGS84 normal at the UE position at time $t$ |
| `snr_sat_ue_dB` | float | dB | link budget (section 5.1) with preset `SAT_UE`, at power `p_max_dBm`. No fading/shadowing, no interference from other nodes |
| `channel_gain` | float | linear | $g = G_{tx}G_{rx}/L_{total}$, with $L_{total} = L_{FSPL} + A_{zen}/\sin\varepsilon$ (in dB) |
| `capacity_bps` | float | bit/s | $B\log_2(1+\mathrm{SNR})$: the UE uses the **whole** band, not yet shared with other UEs |
| `noise_power_dBm` | float | dBm | $-174 + 10\log_{10}(3\times10^{7}) + 7 = -92.23$ dBm |
| `bandwidth_hz` | float | Hz | $3\times10^{7}$ |
| `p_max_dBm` | float | dBm | 48.77 |
| `geometric_visible` | bool | – | $\varepsilon \ge 0^\circ$. Always True in this table |
| `available` | bool | – | $\varepsilon \ge 30^\circ$ **and** $\mathrm{SNR} \ge 0$ dB (`snr_min_comm_dB`) |
| `rst_sat_ue_s`, `rst_status`, `rst_lb_s` | | s | RST of the satellite → **this specific UE** link, using the `available` condition above and the UE motion (section 5.6) |

---

## 3. Table `haps_ue.parquet`: HAPS → UE

**One row** = one (UE, time) pair. Every UE appears at every step, since the HAPS is always high above the UEs.

| Column | Type | Unit | Meaning and computation |
|---|---|---|---|
| `t_idx`, `timestamp`, `ue_id`, `user_type` | | | keys and UE type |
| `haps_ue_distance_m` | float | m | $\lVert \mathbf r_{HAPS} - \mathbf r_{UE}(t) \rVert$ |
| `elev_deg` | float | deg | elevation $\theta$ of the HAPS seen from the UE |
| `snr_haps_ue_dB` | float | dB | link budget (section 5.1) plus excess loss from the LoS probability (section 5.2), preset `HAPS_UE`, at power `p_max_dBm` |
| `channel_gain` | float | linear | $g = G_{tx}G_{rx}/L_{total}$, with $L_{total} = L_{FSPL} + P_{LoS}\xi_{LoS} + (1-P_{LoS})\xi_{NLoS}$ (in dB) |
| `noise_power_dBm` | float | dBm | $-174 + 10\log_{10}(2\times10^{7}) + 5.82 = -95.17$ dBm |
| `bandwidth_hz` | float | Hz | $2\times10^{7}$ |
| `p_max_dBm` | float | dBm | 40 |
| `capacity_bps` | float | bit/s | $B\log_2(1+\mathrm{SNR})$ (whole band) |
| `available` | bool | – | $\mathrm{SNR} \ge 0$ dB |

This table has **no RST**: the HAPS is stationary and always serves the UEs in the area, so RST is meaningless.

**Power and bandwidth.** `p_max_dBm` is the **total** transmit power of the transmitter (HAPS: all beams combined;
satellite: one beam). `snr_*` and `capacity_bps` assume one UE uses all of $P_{max}$ and the whole bandwidth,
so they are **upper bounds**. When sharing among several UEs, use the formulas in section 6.

### 3b. Table `haps_ue_xgain.parquet`: interference gain between HAPS beams

**Frequency plan** assumption: the HAPS transmits several beams, one per served UE, all on the same band
(full frequency reuse). Satellites serving UEs directly share the same S-band channel (cross-tier interference).
The backhaul (FSO / Ka) does not interfere with access. Disable this table with `--no-xgain`.

**One row** = (time, receiving UE $k$, beam aimed at UE $j$): $U^2$ rows per step. The table has no `timestamp`
column (join on `t_idx`) to keep it small.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `t_idx` | int | – | time step |
| `ue_id` | int | – | receiving UE $k$ |
| `beam_ue_id` | int | – | UE $j$ the beam is aimed at |
| `channel_gain` | float | linear | $g_{k\leftarrow j} = g_k\,G(\theta_{jk})/G_{max}$, where $g_k$ = `haps_ue.channel_gain` of UE $k$ and $\theta_{jk}$ = angle at the HAPS between the directions to UE $j$ and UE $k$. For $j = k$ the value equals `haps_ue.channel_gain` exactly (checked in validation) |

The antenna pattern is the uniform circular aperture of 3GPP TR 38.811 §6.4.1:

```math
G(\theta) = G_{max}\,\max\!\Big(4\Big|\frac{J_1(ka\sin\theta)}{ka\sin\theta}\Big|^2,\;10^{-3}\Big),
\qquad ka = \sqrt{G_{max}},\quad G_{max} = 30\text{ dBi}
```

The 3 dB beamwidth is about 5.9°. The −30 dB side-lobe floor is an assumption. Interference from a **satellite** to UE $k$: use `sat_ue.channel_gain`
of (satellite, $k$). The whole 10 km area lies inside the main lobe of one satellite beam (offset ≤ ~2°, error ≤ ~1.5 dB).
Interference from beams serving users outside the area is not modelled.

---

## 4. Table `ue.parquet`: users

**One row** = one (UE, time) pair.

| Column | Type | Unit | Meaning and computation |
|---|---|---|---|
| `ue_id`, `t_idx`, `timestamp` | | | keys |
| `user_type` | str | – | `critical` (20%) or `normal`. Assigned randomly from the seed, constant over the simulation |
| `state` | str | – | mobility state `stationary` / `pedestrian` / `vehicle`, from a Markov chain (section 5.5) |
| `e`, `n` | float | m | position $\mathbf p = (e, n)$ in the ENU plane, origin at the HAPS nadir. Always $\lVert\mathbf p\rVert \le R_{area} = 10$ km |
| `lat`, `lon` | float | deg | `pymap3d.enu2geodetic(e, n, 0)`. UE altitude = 0 m |
| `vx`, `vy` | float | m/s | velocity $\mathbf v = (v_x, v_y)$ East and North at step $t$. Next position: $\mathbf p(t+1) = \mathbf p(t) + \mathbf v(t)\Delta t$, unless the boundary is hit |
| `speed` | float | m/s | $\sqrt{v_x^2 + v_y^2}$ |
| `max_latency_ms` | float | ms | Critical 10, Normal 100 |
| `min_rate_bps` | float | bit/s | Critical $10^6$, Normal $5\times10^6$ |
| `reliability` | float | – | Critical 0.99999, Normal 0.99 |
| `priority` | int | – | Critical 1 (highest), Normal 5 |

---

## 4b. Sensing targets: `target`, `haps_target`, `sat_target`

A **sensing target** is a passive object (vehicle, drone...) with no radio, only reflecting the signal.
Targets are separate from UEs and have their own `target_id`. Targets move with the same Markov model as UEs (section 5.5),
but use a separate random stream. Each target has a sensing QoS, converted into an **illumination time demand**
(section 5.4), so that sensing competes with communication for resources.

**`target.parquet`**: one row per (target, time) pair.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `target_id`, `t_idx`, `timestamp` | | | keys |
| `state`, `e`, `n`, `lat`, `lon`, `vx`, `vy`, `speed` | | | as in table `ue` |
| `rcs_m2` | float | m² | RCS $\sigma$ (default 1 m²) |
| `pd_min` | float | 0–1 | minimum $P_d$ at $P_{fa} = 10^{-6}$ (0.9) |
| `range_err_max_m` | float | m | maximum range error, applied to the CRLB (1 m) |
| `revisit_s` | float | s | revisit period $T_{rev}$: the target must be looked at again every 0.1 s |
| `priority` | int | – | 1, same as critical UEs |

**`haps_target.parquet`** (monostatic: the HAPS transmits and receives, $R$ = `haps_target_distance_m`): one row per (target, time) pair, every target at every step.
**`sat_target.parquet`** (bistatic: satellite transmits, HAPS receives, $R_t$ = `sat_target_distance_m`, $R_r$ = `haps_target_distance_m`): one row per (satellite, target, time) tuple, only rows where the satellite elevation seen from the target is ≥ 20°.

| Column | Type | Unit | Meaning and computation |
|---|---|---|---|
| `elev_deg` | float | deg | elevation of the transmitter (HAPS or satellite) seen from the target |
| `isac_snr_dB` | float | dB | $\mathrm{SNR}_s$ at the reference dwell $N_pT_p = 0.64$ ms (section 5.4) |
| `isac_pd` | float | 0–1 | Swerling 1 $P_d$ at the reference dwell |
| `isac_range_crlb_m` | float | m | CRLB $\sigma_R$ at the reference dwell ($B$ = 20 MHz mono, 30 MHz bi) |
| `dwell_req_s` | float | s | minimum dwell to meet **both** $P_d \ge$ `pd_min` **and** $\sigma_R \le$ `range_err_max_m` |
| `duty` | float | – | `dwell_req_s / revisit_s`: share of the transmitter's time taken by this target |
| `sensing_feasible` | bool | – | `duty` ≤ 1 |

For one transmitter, the total `duty` of the served targets must be ≤ 1; the remaining time is left for communication.
With the default parameters: monostatic needs a dwell of about 2.8–4.3 ms (duty 3–4 %). Bistatic needs 0.26–2.1 s (duty 2.6–21), so it is **infeasible**
with RCS 1 m². This is physics, not a bug: the echo from a satellite 550–1000 km away is too weak.

---

## 5. Detailed formulas

### 5.0 Orbits and geometry

SGP4 gives position and velocity in TEME. Conversion to ECEF is a rotation about the $z$ axis by GMST
(Vallado et al., 2006). Polar motion and UT1−UTC are neglected:

```math
R_3(\theta) = \begin{pmatrix} \cos\theta & \sin\theta & 0 \\ -\sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix},
\qquad
\mathbf r_{ECEF} = R_3(\theta_{GMST})\,\mathbf r_{TEME},
\qquad
\mathbf v_{ECEF} = R_3(\theta_{GMST})\,\mathbf v_{TEME} - \boldsymbol\omega_E \times \mathbf r_{ECEF}
```

with $\boldsymbol\omega_E = (0, 0, 7.2921158553\times10^{-5})$ rad/s. GMST follows Meeus (1998):

```math
\theta_{GMST} = 280.46061837^\circ + 360.98564736629^\circ\,(JD - 2451545.0) + 0.000387933^\circ\,T^2 - \frac{T^3}{38\,710\,000}^\circ,
\qquad T = \frac{JD - 2451545.0}{36525}
```

Range and elevation from an observer $\mathbf r_o$ with WGS84 normal
$\hat{\mathbf n} = (\cos\varphi\cos\lambda,\ \cos\varphi\sin\lambda,\ \sin\varphi)$:

```math
d = \lVert \mathbf r_{sat} - \mathbf r_o \rVert,
\qquad
\varepsilon = \arcsin\!\left(\frac{(\mathbf r_{sat} - \mathbf r_o)\cdot\hat{\mathbf n}}{d}\right)
```

### 5.1 RF link budget

```math
L_{FSPL}\,[\mathrm{dB}] = 20\log_{10}\!\left(\frac{4\pi d f}{c}\right)
\qquad\text{(ITU-R P.525)}
```

```math
L_{atm}\,[\mathrm{dB}] = \frac{A_{zen}}{\sin\varepsilon}
\qquad\text{(cosecant law, ITU-R P.618; valid for } \varepsilon \gtrsim 10^\circ\text{)}
```

When $\varepsilon \le 0^\circ$ (no line of sight), $L_{atm}$, and hence SNR and `channel_gain`, are set to NaN, so the link is unavailable.

```math
L_{total} = L_{FSPL} + L_{atm} + L_{excess}
\qquad
N\,[\mathrm{dBm}] = -174 + 10\log_{10} B + NF
```

```math
\mathrm{SNR}\,[\mathrm{dB}] = P_{tx} + G_{tx} + G_{rx} - L_{total} - N
```

```math
g = 10^{(G_{tx} + G_{rx} - L_{total})/10}
\qquad\text{(linear, column } \texttt{channel\_gain}\text{)}
```

```math
C = B\log_2\!\left(1 + 10^{\mathrm{SNR}/10}\right)
\qquad\text{(Shannon bound)}
```

### 5.2 HAPS–UE excess loss

```math
P_{LoS}(\theta) = \frac{1}{1 + a\,\exp\!\big(-b(\theta - a)\big)},
\qquad
L_{excess} = P_{LoS}\,\xi_{LoS} + (1 - P_{LoS})\,\xi_{NLoS}
```

with $\theta$ = `elev_deg` (degrees), $a = 9.61$, $b = 0.16$, $\xi_{LoS} = 1$ dB, $\xi_{NLoS} = 20$ dB.

### 5.3 Satellite → HAPS FSO

**Parameters**

| Parameter | Value |
|---|---|
| Wavelength | $\lambda = 1550$ nm |
| Divergence angle | $\theta_{div} = 20$ µrad |
| Receive aperture | $D_r = 8$ cm |
| Satellite jitter | $\theta_j = 0.3$ µrad |
| Receiver position offset | $\sigma_{Rd} = 1$ m |
| Transmit power | $P_t = 15$ dBm |
| Responsivity | $\mathcal R = 0.9$ A/W |
| Noise standard deviation | $\sigma_n = 10^{-7}$ A |
| Stratospheric attenuation coefficient | $\alpha = 0.02$ km⁻¹ |
| Stratosphere thickness | $H_{st} = 28$ km |
| Bandwidth | $B = 1550$ MHz |

Link length $L$ = `sat_haps_distance_m` (true slant range). Zenith angle $\zeta = 90^\circ - \varepsilon$.

**Stratospheric attenuation** (Beer–Lambert):

```math
h_a = \exp\!\left(-\alpha H_{st}\sec\zeta\right)
```

**Pointing error**, with $k = 2\pi/\lambda$:

```math
w_0 = \frac{2\lambda}{\pi\theta_{div}},
\qquad
w_L = w_0\sqrt{1 + \left(\frac{2L}{k w_0^2}\right)^2}
```

```math
v = \frac{\sqrt{\pi}\,D_r}{2\sqrt2\,w_L},
\qquad
A_0 = \operatorname{erf}^2(v),
\qquad
w_{L,eq}^2 = w_L^2\,\frac{\sqrt\pi\,\operatorname{erf}(v)}{2v\,e^{-v^2}}
```

```math
\sigma_s = \sqrt{\sigma_{Rd}^2 + (\theta_j L)^2},
\qquad
\phi = \frac{w_{L,eq}}{2\sigma_s},
\qquad
A = A_0 \quad (\mu = 0,\ \text{symmetric jitter})
```

**Maximum SNR, PDF and mean SNR:**

```math
\gamma_{max} = \left(\frac{\mathcal R\,P_t\,h_a\,A}{\sigma_n}\right)^2
\qquad\rightarrow\ \texttt{fso\_gamma\_max\_dB}
```

```math
f_\gamma(\gamma) = \frac{\phi^2}{2\gamma}\left(\frac{\gamma}{\gamma_{max}}\right)^{\phi^2/2},
\qquad 0 < \gamma \le \gamma_{max}
```

```math
\mathbb E[\gamma] = \int_0^{\gamma_{max}} \gamma\,f_\gamma(\gamma)\,d\gamma = \gamma_{max}\,\frac{\phi^2}{\phi^2 + 2}
\qquad\rightarrow\ \texttt{fso\_mean\_snr\_dB}
```

**Ergodic capacity.** Substituting $u = (\gamma/\gamma_{max})^{\phi^2/2}$ gives $f_\gamma\,d\gamma = du$:

```math
C_{FSO} = B\int_0^{\gamma_{max}} \log_2(1+\gamma)\,f_\gamma(\gamma)\,d\gamma
       = B\int_0^{1} \log_2\!\left(1 + \gamma_{max}\,u^{2/\phi^2}\right)du
\qquad\rightarrow\ \texttt{fso\_capacity\_bps}
```

The substituted integral is evaluated with 256-point Gauss–Legendre quadrature. Checked against direct integration
of the original form: relative difference $< 10^{-6}$.

### 5.4 ISAC (radar equation; Skolnik, Richards, Willis)

Parameters: RCS $\sigma = 1$ m², reference dwell $N_p = 64$ pulses × $T_p = 10$ µs, $P_{fa} = 10^{-6}$,
$F = 10^{NF/10}$.

**Monostatic** (HAPS transmits and receives, $G_t = G_r = 30$ dBi):

```math
\mathrm{SNR}_s = \frac{P_t\,G_t\,G_r\,\lambda^2\,\sigma\,N_p\,T_p}{(4\pi)^3\,R^4\,k_B\,T_0\,F}
```

**Bistatic** (satellite transmits with $G_t = 30$ dBi; HAPS receives with $G_r = 30$ dBi):

```math
\mathrm{SNR}_s = \frac{P_t\,G_t\,G_r\,\lambda^2\,\sigma\,N_p\,T_p}{(4\pi)^3\,R_t^2\,R_r^2\,k_B\,T_0\,F}
```

The processing gain $N_p B T_p$ cancels against the noise $k_B T_0 B F$, so $B$ does not appear in the formula.

**Detection probability** (Swerling 1) and **range CRLB**:

```math
P_d = P_{fa}^{\,1/(1 + \mathrm{SNR}_s)},
\qquad
\sigma_R = \frac{c}{4\pi\,B_{rms}\sqrt{2\,\mathrm{SNR}_s}},
\qquad
B_{rms} = \frac{B}{\sqrt{12}}
```

**From QoS to resource demand.** The required SNR is the tighter of the two constraints:

```math
\mathrm{SNR}_{req} = \max\!\left(\frac{\ln P_{fa}}{\ln P_{d,\min}} - 1,\;
\frac{1}{2}\Big(\frac{c}{4\pi B_{rms}\,\sigma_{R,\max}}\Big)^2\right)
```

With $P_{d,\min} = 0.9$ and $P_{fa} = 10^{-6}$ the $P_d$ constraint is tighter: $\mathrm{SNR}_{req} = 21.14$ dB.
$\mathrm{SNR}_s$ is proportional to the coherent integration time $N_pT_p$, so:

```math
T_{dwell} = N_pT_p\,\frac{\mathrm{SNR}_{req}}{\mathrm{SNR}_s},
\qquad
\text{duty} = \frac{T_{dwell}}{T_{rev}}
```

Ground clutter is not modelled, so the real $\mathrm{SNR}_s$ will be lower.

### 5.5 UE mobility (discrete Markov chain, $\Delta t = 1$ s)

State $s \in \{\text{stationary}, \text{pedestrian}, \text{vehicle}\}$:

```math
\Pr\{s(t+1) = j \mid s(t) = i\} = P_{ij},
\qquad
P = \begin{pmatrix} 0.980 & 0.015 & 0.005 \\ 0.020 & 0.970 & 0.010 \\ 0.010 & 0.020 & 0.970 \end{pmatrix}
```

The initial state is drawn from the stationary distribution $\boldsymbol\pi P = \boldsymbol\pi$, so $\boldsymbol\pi = (0.452,\ 0.355,\ 0.194)$.
At every state change the UE draws a new speed $\lVert\mathbf v\rVert \sim \mathcal U[0,0],\ \mathcal U[1,2],\ \mathcal U[10,20]$ m/s.

```math
\psi(t+1) = \psi(t) + \mathcal N\!\left(0,\ (10^\circ)^2\right),
\qquad
\mathbf p(t+1) = \mathbf p(t) + \mathbf v(t)\,\Delta t
```

Mirror reflection when $\lVert\mathbf p\rVert > R_{area}$, with $\hat{\mathbf n} = \mathbf p/\lVert\mathbf p\rVert$:

```math
\mathbf p \leftarrow \hat{\mathbf n}\,\big(2R_{area} - \lVert\mathbf p\rVert\big),
\qquad
\hat{\mathbf d} \leftarrow \hat{\mathbf d} - 2(\hat{\mathbf d}\cdot\hat{\mathbf n})\,\hat{\mathbf n}
```

### 5.6 RST (Remaining Service Time)

```math
\mathrm{RST}(t_k) = t_{exit} - t_k,
\qquad
t_{exit} = \min\{\, t_m > t_k : \text{the link is no longer available at } t_m \,\}
```

- The true exit time $t^\star$ lies in $(t_{exit} - \Delta t,\ t_{exit}]$, so
  $0 \le \mathrm{RST} - (t^\star - t_k) < \Delta t$. Checked with skyfield at 0.1 s steps: offsets from 0 to 0.9 s.
- If the service interval lasts until the last sample $t_{last}$, $t_{exit}$ is unknown:

```math
\mathrm{RST} = \text{NaN},\qquad \texttt{rst\_status} = 2,\qquad \texttt{rst\_lb\_s} = t_{last} + \Delta t - t_k \;\le\; \mathrm{RST}_{true}
```

- For Sat–UE, the "available" condition is re-evaluated at every step from the UE's new position.

---

## 6. Quantities not stored: how to derive them from the data

Notation: $g$ = `channel_gain` (linear), $N$ = `noise_power_dBm`, $B$ = `bandwidth_hz`,
$p$ is the transmit power (dBm when written $p_{\mathrm{dBm}}$, W when linear).

| Needed | How to compute it from the existing columns |
|---|---|
| **SNR at a power $p$ other than $P_{max}$** | $\mathrm{SNR_{dB}}(p) = p_{\mathrm{dBm}} + 10\log_{10} g - N$ (table `sat_haps` uses the corresponding `rf_*` columns) |
| **Received power** | $P_{rx}\,[\mathrm{dBm}] = p_{\mathrm{dBm}} + 10\log_{10} g$ |
| **SINR when several nodes share the band** | UE $k$ served by the HAPS with beam $k$ at power $p_k$: $\mathrm{SINR}_k = \dfrac{p_k\,g_{k\leftarrow k}}{N + \sum_{j\neq k} p_j\,g_{k\leftarrow j} + \sum_{s} p_s\,g_{s,k}}$ (linear). $g_{k\leftarrow j}$ comes from `haps_ue_xgain`; $g_{s,k}$ is `sat_ue.channel_gain` of the satellites $s$ transmitting to other UEs on the same channel. For a UE served by a satellite, swap the roles. HAPS power constraint: $\sum_k p_k \le P_{max}$ |
| **Rate with a bandwidth share** | $R_i = B_i\log_2\!\left(1 + \dfrac{p_i\,g_i}{N_0 B_i}\right)$, with $N_0\,[\mathrm{dBm/Hz}] = N - 10\log_{10}B$ |
| **Minimum power to reach `min_rate_bps`** | $p_{i,min} = \left(2^{R_{min}/B_i} - 1\right)\dfrac{N_0 B_i}{g_i}$ |
| **End-to-end capacity through the HAPS** | $\min\!\big(C_{backhaul}(t),\ \sum_i R_i(t)\big)$, with $C_{backhaul}$ = `fso_capacity_bps` or `rf_capacity_bps` of the satellite the HAPS uses at $t$ |
| **Propagation delay** (to compare with `max_latency_ms`) | $\tau = d/c$. Through the HAPS: $\tau = (d_{Sat\text{–}HAPS} + d_{HAPS\text{–}UE})/c$. Direct: $\tau = d_{Sat\text{–}UE}/c$. Processing and queueing delays not included |
| **Doppler shift** | join with `sat_haps` on (`t_idx`, `sat_id`) to get $\mathbf v_{sat}$: $f_D = -\dfrac{\mathbf v_{sat}\cdot\hat{\mathbf u}}{\lambda}$, $\hat{\mathbf u} = \dfrac{\mathbf r_{sat} - \mathbf r_{rx}}{\lVert\mathbf r_{sat} - \mathbf r_{rx}\rVert}$. UEs are slow ($\le 20$ m/s), so their velocity can be ignored |
| **UE position in ECEF** | `pymap3d.geodetic2ecef(lat, lon, 0)` from table `ue` |
| **Satellite position in `sat_ue`** | join with `sat_haps` on (`t_idx`, `sat_id`). A satellite with $\varepsilon \ge 20^\circ$ seen from a UE ($\le 10$ km from the HAPS) is always present in `sat_haps` |
| **Zenith angle** | $\zeta = 90^\circ - \varepsilon$ |
| **Instantaneous fading** | $g_{inst} = g\,\lvert h\rvert^2$, with $h = \sqrt{\tfrac{K}{K+1}} + \sqrt{\tfrac{1}{K+1}}\,\mathcal{CN}(0,1)$, so $\mathbb E\lvert h\rvert^2 = 1$ (`rf_link.rician_power_gain`) |
| **Shadowing** | $\mathrm{SNR_{dB}} + X$, with $X \sim \mathcal N(0, \sigma_{sh}^2)$ [dB] (`rf_link.shadowing_db`) |
| **Instantaneous FSO SNR** | $\gamma = \gamma_{max}\,U^{2/\phi^2}$, $U \sim \mathcal U(0,1)$. $\phi$ from `fso_sat_haps.pointing_error(L)` |
| **$P_d$ for a Swerling 0 target** | Albersheim approximation: `isac.pd_albersheim(isac_snr_dB)` |
| **Handover time** | $t_{HO} = t + \mathrm{RST}(t)$ of the satellite in use. Replacement satellite: pick among the satellites with `available` = True at $t_{HO}$ (e.g. largest RST) |
| **Censored RST** | only $\mathrm{RST} \ge$ `rst_lb_s` is known. Do not substitute `rst_lb_s` as the true value; treat it as censored data (survival analysis), or run a longer simulation |
| **Number of usable satellites at $t$** | $\lvert\{\texttt{sat\_id} : \texttt{available}\}\rvert$ per `t_idx` (table `sat_haps`, or `sat_ue` per UE) |

---

## 7. `metadata.json`

| Key | Content |
|---|---|
| `config` | all run parameters: orbit file, start time, duration, dt, number of UEs, seed, HAPS position, thresholds |
| `orbit_snapshot` | path and SHA-256 of the orbit file, number of satellites loaded / kept, `rejected` (ID: rejection reason) |
| `ue_config` | mobility parameters (matrix $P$, speeds, QoS) |
| `presets` | radio, FSO and ISAC parameters used |
| `radio_notes` | meaning of `p_max_dBm`, frequency plan, how to obtain interference gains |
| `units`, `rst_status`, `assumptions` | conventions |
| `row_counts` | number of rows per table |
| `validation` | automatic checks: NaN/Inf, orbit continuity, SNR vs range, RST, available ⊆ visible, UEs inside the area |
