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

ENVIRONMENTS = ('dense_urban', 'urban', 'suburban')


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
    lambda_deficit: float = 1.0
    lambda_switch: float = 0.05
    sensing_east_m: float = 2000.0
    sensing_north_m: float = 0.0
    sensing_power_w: float = 8.0
    sensing_rcs_m2: float = 1.0
    sensing_min_snr_db: float = 13.0
    sensing_nf_db: float = 5.82
    sensing_pulses: int = 64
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

    @property
    def antennas(self):
        return self.nx * self.ny

    def validate(self):
        def need(ok, msg):
            if not ok: raise ValueError(msg)
        for f in ('slots', 'ues', 'satellites', 'nx', 'ny', 'max_streams', 'sensing_pulses'):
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
# Radio and UE assumptions of the v2 tables (rf_link.HAPS_UE / SAT_UE, haps_ue defaults): HAPS 2 GHz, 20 MHz,
# 40 dBm, NF 5.82 dB, one beam per served UE; S-band LEO direct link; 50 UEs, 20 % critical. Sensing reserves
# 7 W >= the 6.87 W its 13 dB SNR needs (served first). Demand 2/6/10 Mbps (2x the v2 default 1/5 Mbps): with RZF
# and equal power ~90 % of slots miss some HAPS demand, ~60 % are fixable by power allocation, ~30 % need trade-offs.
PROFILES['datagen_sband'] = replace(PROFILES['repo_2ghz'], profile='datagen_sband', haps_bw_hz=20e6, ues=50,
                                    max_streams=50, sensing_power_w=7.0,
                                    rate_c_bps=2e6, rate_i_bps=6e6, rate_n_bps=10e6)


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
