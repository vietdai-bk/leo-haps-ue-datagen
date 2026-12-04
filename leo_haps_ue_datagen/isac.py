"""ISAC sensing SNR (RF radar equation). Sensing SNR != communication SNR.

Monostatic (HAPS transmits the shared ISAC waveform and receives the echo from a ground UE/target):
  SNR_s = Pt Gt Gr lambda^2 sigma Gp / ((4pi)^3 R^4 k T0 B F Ls),  Gp = Np * B * Tp (coherent)
        = Pt Gt Gr lambda^2 sigma Np Tp / ((4pi)^3 R^4 k T0 F Ls)
  (Skolnik, Radar Handbook 3rd ed., ch.1; Richards, Fundamentals of Radar Signal Processing, ch.2)
Bistatic (satellite transmits, HAPS receives the echo): R^4 -> Rt^2 Rr^2 (Willis, Bistatic Radar, ch.4).
Detection: Swerling 1, P_d = P_fa^(1/(1+SNR)) (Richards eq. 6.x);
           Swerling 0 via Albersheim's approximation (valid 1e-7<=Pfa<=1e-3, 0.1<=Pd<=0.9).
Range accuracy (CRLB): sigma_R = c / (2 * 2pi * B_rms * sqrt(2 SNR)), B_rms = B/sqrt(12) for a flat spectrum.
Sensing targets are passive objects (no radio). Each has a QoS (SENSING_QOS); since SNR grows linearly with
the coherent dwell N_p*T_p, the QoS becomes a resource demand: dwell_req = N_p T_p * SNR_req / SNR and
duty = dwell_req / revisit (share of the illuminator's time). Feasible iff duty <= 1.
ALL default parameters are SIMULATION ASSUMPTIONS.
"""
import numpy as np

from leo_haps_ue_datagen.rf_link import HAPS_UE, SAT_UE

K_BOLTZ = 1.380649e-23
T0 = 290.0
C_LIGHT = 299_792_458.0

# HAPS monostatic: same radio, band and array as rf_link.HAPS_UE (shared ISAC waveform)
HAPS_MONO = dict(f_hz=HAPS_UE["f_hz"], B_hz=HAPS_UE["B_hz"], P_tx_dBm=HAPS_UE["P_tx_dBm"], G_tx_dBi=HAPS_UE["G_tx_dBi"],
                 G_rx_dBi=HAPS_UE["G_tx_dBi"], NF_dB=HAPS_UE["NF_dB"], L_s_dB=0.0, N_p=64, T_p_s=10e-6)
# Bistatic: satellite transmitter of rf_link.SAT_UE, HAPS array receiver
SAT_HAPS_BI = dict(f_hz=2e9, B_hz=30e6, P_tx_dBm=SAT_UE["P_tx_dBm"], G_tx_dBi=SAT_UE["G_tx_dBi"], G_rx_dBi=30.0,
                   NF_dB=HAPS_MONO["NF_dB"], L_s_dB=0.0, N_p=64, T_p_s=10e-6)
RCS_M2 = 1.0
P_FA = 1e-6
# per-target sensing QoS (assumption): detect with Pd >= 0.9, range error <= 1 m, one look every 100 ms
SENSING_QOS = dict(pd_min=0.9, range_err_max_m=1.0, revisit_s=0.1, priority=1)


def _db(x):
    return 10 * np.log10(x)


def _common_db(p, rcs_m2):
    lam = C_LIGHT / p["f_hz"]
    return (p["P_tx_dBm"] - 30 + p["G_tx_dBi"] + p["G_rx_dBi"] + _db(lam**2) + _db(rcs_m2)
            + _db(p["N_p"] * p["T_p_s"]) - _db((4 * np.pi) ** 3) - _db(K_BOLTZ * T0)
            - p["NF_dB"] - p["L_s_dB"])


def snr_monostatic_db(R_m, rcs_m2=RCS_M2, p=HAPS_MONO):
    return _common_db(p, np.asarray(rcs_m2, float)) - 40 * np.log10(np.asarray(R_m, float))


def snr_bistatic_db(R_t_m, R_r_m, rcs_m2=RCS_M2, p=SAT_HAPS_BI):
    return (_common_db(p, np.asarray(rcs_m2, float)) - 20 * np.log10(np.asarray(R_t_m, float))
            - 20 * np.log10(np.asarray(R_r_m, float)))


def pd_swerling1(snr_db, p_fa=P_FA):
    return p_fa ** (1.0 / (1.0 + 10 ** (np.asarray(snr_db) / 10)))


def pd_albersheim(snr_db, p_fa=P_FA):
    """Swerling 0, single (already integrated) look: invert SNR = A + 0.12AB + 1.7B (N = 1)."""
    A = np.log(0.62 / p_fa)
    z = np.asarray(snr_db) / (6.2 + 4.54 / np.sqrt(1.44))
    B = (10**z - A) / (0.12 * A + 1.7)
    # Albersheim is only valid for 0.1 <= Pd <= 0.9; clip so it stays a probability >= Pfa
    return np.clip(1.0 / (1.0 + np.exp(-B)), p_fa, 1.0)


def range_crlb_m(snr_db, B_hz):
    b_rms = B_hz / np.sqrt(12.0)
    return C_LIGHT / (2 * 2 * np.pi * b_rms * np.sqrt(2 * 10 ** (np.asarray(snr_db) / 10)))


def snr_req_db(B_hz, qos=SENSING_QOS, p_fa=P_FA):
    """Smallest SNR meeting both Pd >= pd_min (Swerling 1) and CRLB <= range_err_max_m."""
    snr_pd = np.log(p_fa) / np.log(qos["pd_min"]) - 1
    snr_range = (C_LIGHT / (4 * np.pi * B_hz / np.sqrt(12.0) * qos["range_err_max_m"])) ** 2 / 2
    return _db(max(snr_pd, snr_range))


def sensing_metrics(snr_db, p, qos=SENSING_QOS, p_fa=P_FA):
    """Pd and CRLB at the preset's reference dwell, plus the dwell / duty the QoS needs."""
    snr_db = np.asarray(snr_db, float)
    dwell = p["N_p"] * p["T_p_s"] * 10 ** ((snr_req_db(p["B_hz"], qos, p_fa) - snr_db) / 10)
    duty = dwell / qos["revisit_s"]
    return dict(isac_snr_dB=snr_db, isac_pd=pd_swerling1(snr_db, p_fa), isac_range_crlb_m=range_crlb_m(snr_db, p["B_hz"]),
                dwell_req_s=dwell, duty=duty, sensing_feasible=duty <= 1)
