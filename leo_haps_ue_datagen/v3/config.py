"""v3 episode configuration: one flat dataclass, two named profiles, shared physical constants.

Values are the proposed configuration recorded in parameter_registry.json (notes "Ku: ...; 2 GHz: ...").
They are simulation assumptions, not measured Starlink/HAPS data.
"""
import json
from dataclasses import asdict, dataclass, fields, replace

C = 299792458.0            # m/s
KB = 1.380649e-23          # J/K
T0 = 290.0                 # K, noise reference temperature
RE = 6371000.0             # m, spherical Earth
MU = 398600441800000.0     # m^3/s^2

ENVIRONMENTS = ('dense_urban', 'urban', 'suburban', 'los')

# Standardized 5QI characteristics, 3GPP TS 23.501 Table 5.7.4-1 (Rel-17):
# 5QI -> (resource type, default priority level, packet delay budget [ms], packet error rate, example service).
# Values to be checked against the release cited in the paper. Only these 5QIs are accepted in the config.
FIVEQI = {
    1: ('GBR', 20, 100.0, 1e-2, 'conversational voice'),
    2: ('GBR', 40, 150.0, 1e-3, 'conversational video (live streaming)'),
    9: ('non-GBR', 90, 300.0, 1e-6, 'video (buffered), TCP-based: www, e-mail, chat, ftp'),
    65: ('GBR', 7, 75.0, 1e-2, 'mission critical push-to-talk voice (MCPTT)'),
    66: ('GBR', 20, 100.0, 1e-2, 'non-mission-critical push-to-talk voice'),
    67: ('GBR', 15, 100.0, 1e-3, 'mission critical video user plane'),
    69: ('non-GBR', 5, 60.0, 1e-6, 'mission critical delay-sensitive signalling'),
    70: ('non-GBR', 55, 200.0, 1e-6, 'mission critical data'),
}


@dataclass(frozen=True)
class Config:
    profile: str = 'research_ku'
    slots: int = 300
    dt_s: float = 1.0
    ues: int = 20
    satellites: int = 6
    lat_deg: float = 35.6762
    lon_deg: float = 139.6503
    haps_alt_m: float = 20000.0
    leo_alt_m: float = 550000.0
    ue_radius_m: float = 10000.0
    min_leo_elev_deg: float = 30.0
    min_bh_elev_deg: float = 30.0
    min_haps_elev_deg: float = 10.0
    leo_f_hz: float = 12e9
    leo_bw_hz: float = 30e6
    leo_power_w: float = 75.34
    leo_tx_gain_db: float = 30.0
    ue_leo_rx_gain_db: float = 30.0
    leo_nf_db: float = 7.0
    min_leo_snr_db: float = 0.0
    leo_shadow_std_db: float = 2.0
    gas_zenith_db: float = 0.15
    cloud_coeff_db_m2_kg: float = 0.08
    rain_k: float = 0.024
    rain_alpha: float = 1.18
    rain_height_km: float = 4.0
    rain_path_factor: float = 0.7
    haps_f_hz: float = 2e9
    haps_bw_hz: float = 20e6
    haps_power_w: float = 100.0
    haps_nf_db: float = 7.0
    nx: int = 16
    ny: int = 16
    max_streams: int = 8
    haps_peak_gain_db: float = 30.0
    haps_ue_rx_gain_db: float = 0.0
    rician_k: float = 5.0
    scatter_rho: float = 0.9
    shadow_rho: float = 0.98
    sf_los_db: float = 3.0
    sf_nlos_db: float = 6.0
    clutter_nlos_db: float = 20.0
    los_rho: float = 0.98
    environment: str = 'urban'
    critical_fraction: float = 0.2
    important_fraction: float = 0.3
    weight_c: float = 5.0
    weight_i: float = 3.0
    weight_n: float = 1.0
    qmin_c: float = 1.0
    qmin_i: float = 0.8
    qmin_n: float = 0.6
    rate_c_bps: float = 1e6
    rate_i_bps: float = 3e6
    rate_n_bps: float = 5e6
    fiveqi_c: int = 67                 # critical: mission critical video (GBR)
    fiveqi_i: int = 70                 # important: mission critical data
    fiveqi_n: int = 9                  # normal: best effort
    # DRL reward r = Q/W - lambda_deficit D/W - lambda_critical D_C/(N_C+K) - lambda_bh_ho H_BH - lambda_ue_ho H_UE/U
    lambda_deficit: float = 1.0        # shortfall below Q_min of every user (weighted, normalized by W)
    lambda_critical: float = 2.0       # extra penalty on the critical shortfall (constraint C1 and critical sensing)
    lambda_bh_ho: float = 0.1          # per backhaul (FSO) handover: re-pointing / acquisition
    lambda_ue_ho: float = 0.1          # per fraction of UEs that change their serving node
    sensing_targets: int = 2           # K: critical UEs that the HAPS also tracks by radar (HAPS-only sensing)
    sensing_power_w: float = 8.0       # cap on the total HAPS sensing power (sum over the K targets)
    sensing_rcs_m2: float = 1.0
    sensing_min_snr_db: float = 13.0
    sensing_nf_db: float = 5.82
    sensing_pulses: int = 256          # 256 x 10 us = 2.56 ms coherent dwell per target and slot
    sensing_pulse_s: float = 1e-5
    sensing_rx_gain_db: float = 30.0
    sensing_extra_loss_db: float = 0.0
    sensing_pfa: float = 1e-6
    fso_lambda_m: float = 1.55e-6
    fso_div_rad: float = 2e-5          # FULL divergence angle (waist w0 = 2 lambda / (pi theta))
    fso_aperture_m: float = 0.08
    fso_jitter_rad: float = 3e-7
    fso_displacement_m: float = 1.0
    fso_power_dbm: float = 15.0
    fso_responsivity: float = 0.9
    fso_noise_a: float = 1e-7
    fso_alpha_km: float = 0.02
    fso_height_km: float = 28.0
    fso_bw_hz: float = 1.55e9
    fso_min_bps: float = 1e6
    rst_lookahead_s: float = 240.0     # orbit propagated this long after the episode, so RST is not cut at its end

    @property
    def antennas(self):
        return self.nx * self.ny

    def validate(self):
        def need(ok, msg):
            if not ok: raise ValueError(msg)
        for f in ('slots', 'ues', 'satellites', 'nx', 'ny', 'max_streams', 'sensing_pulses', 'sensing_targets'):
            need(isinstance(getattr(self, f), int) and getattr(self, f) >= 1, f'{f} must be a positive int')
        for f in ('dt_s', 'haps_alt_m', 'leo_alt_m', 'ue_radius_m', 'leo_f_hz', 'leo_bw_hz', 'leo_power_w',
                  'haps_f_hz', 'haps_bw_hz', 'haps_power_w', 'fso_lambda_m', 'fso_div_rad', 'fso_aperture_m',
                  'fso_bw_hz', 'fso_noise_a', 'fso_responsivity', 'rate_c_bps', 'rate_i_bps', 'rate_n_bps',
                  'sensing_pulse_s', 'sensing_rcs_m2'):
            need(getattr(self, f) > 0, f'{f} must be > 0')
        for f in ('scatter_rho', 'shadow_rho', 'los_rho'):
            need(0 <= getattr(self, f) < 1, f'{f} must be in [0, 1)')
        need(self.critical_fraction >= 0 and self.important_fraction >= 0
             and self.critical_fraction + self.important_fraction <= 1, 'class fractions must be >= 0 and sum <= 1')
        need(self.environment in ENVIRONMENTS, f'environment must be one of {ENVIRONMENTS}')
        need(0 <= self.sensing_power_w <= self.haps_power_w, 'sensing_power_w must be in [0, haps_power_w]')
        need(self.rst_lookahead_s >= 0, 'rst_lookahead_s must be >= 0')
        for f in ('lambda_deficit', 'lambda_critical', 'lambda_bh_ho', 'lambda_ue_ho'):
            need(getattr(self, f) >= 0, f'{f} must be >= 0')
        need(self.ues >= self.sensing_targets + 2,
             'ues must be >= sensing_targets + 2 (K critical targets plus one important and one normal UE)')
        for f in ('fiveqi_c', 'fiveqi_i', 'fiveqi_n'):
            need(getattr(self, f) in FIVEQI, f'{f} must be one of the 5QIs in FIVEQI {sorted(FIVEQI)}')
        need(self.max_streams <= self.antennas, 'max_streams must be <= nx*ny')
        need(self.haps_alt_m < self.leo_alt_m, 'HAPS must be below the LEO shell')
        need(self.ue_radius_m > 20.0 * self.dt_s, 'one mobility step (<= 20 m/s) must not cross the UE disc')
        need(-90 <= self.lat_deg <= 90, 'lat_deg out of range')
        return self

    def to_json(self):
        return asdict(self)


PROFILES = {
    'research_ku': Config(),
    'repo_2ghz': Config(profile='repo_2ghz', leo_f_hz=2e9, ue_leo_rx_gain_db=0.0, gas_zenith_db=0.1,
                        cloud_coeff_db_m2_kg=0.0, rain_k=0.0, haps_bw_hz=600e6, haps_power_w=10.0, haps_nf_db=5.82),
}
# Radio and UE assumptions taken over from the former v2 tables generator (removed; see git history): HAPS 2 GHz, 20 MHz,
# 40 dBm, NF 5.82 dB, one beam per served UE; S-band LEO direct link; 50 UEs, 20 % critical.
# Sensing: K = 2 critical UEs tracked by the HAPS; each needs ~1.7-2.8 W for 13 dB with 256 pulses, the sensing
# power is capped at 7 W in total. Demand per 3GPP-mapped class (see FIVEQI): critical 3 Mbps (5QI 67, MC video,
# TS 22.261 public safety ~3.5 Mbps), important 2 Mbps (5QI 70, MC data), normal 1 Mbps (5QI 9, TS 22.261
# satellite pedestrian 1 Mbps).
# Backhaul: S = 40 candidate satellites (of ~110 that cross 30 deg in 300 s; at least ~9, on average ~20, usable per
# slot). B_BH = 15 MHz is the share of the LEO backhaul allocated to this HAPS (B_s^BH): capacity ~67/93/124 Mbps
# (p10/median/p90) at 4-8.7 bit/s/Hz, comparable to the ~90 Mbps demand, so the backhaul choice matters.
PROFILES['datagen_sband'] = replace(PROFILES['repo_2ghz'], profile='datagen_sband', haps_bw_hz=20e6, ues=50,
                                    max_streams=50, sensing_power_w=7.0, satellites=40, fso_bw_hz=15e6,
                                    rate_c_bps=3e6, rate_i_bps=2e6, rate_n_bps=1e6)

# Paper profile, following the system model of the AM-PPO-SCA slides: Ku-band LEO-UE link with rain / cloud loss,
# HAPS-UE at 2 GHz with free-space loss in line of sight (Rician K = 5 only for the MU-MIMO channel vectors), FSO
# backhaul, HAPS-only sensing. The slides fix no load or array size: 8 x 8 elements and the demand are chosen so that
# the association and the power allocation both matter. 24 dBi = 30 dBi - 6 dB for a quarter of the elements;
# 16 x more pulses (41 ms dwell) keep the sensing power of the 16 x 16 array.
PROFILES['paper_ku'] = replace(PROFILES['datagen_sband'], profile='paper_ku', leo_f_hz=12e9, ue_leo_rx_gain_db=30.0,
                               gas_zenith_db=0.15, cloud_coeff_db_m2_kg=0.08, rain_k=0.024,
                               environment='los', sf_los_db=0.0, nx=8, ny=8, haps_peak_gain_db=24.0,
                               sensing_rx_gain_db=24.0, sensing_pulses=4096,
                               rate_c_bps=20e6, rate_i_bps=13e6, rate_n_bps=6.5e6,
                               lambda_bh_ho=1.0)   # reward units: ~0.5 s of full service lost for FSO re-pointing


def profile(name, **overrides):
    if name not in PROFILES:
        raise ValueError(f'unknown profile {name!r}; choose from {sorted(PROFILES)}')
    return replace(PROFILES[name], **overrides).validate()


def load(path):
    """Config from a JSON file written by to_json (unknown keys are an error)."""
    data = json.loads(open(path, encoding='utf-8').read())
    names = {f.name for f in fields(Config)}
    bad = set(data) - names
    if bad:
        raise ValueError(f'unknown config keys: {sorted(bad)}')
    return Config(**data).validate()
