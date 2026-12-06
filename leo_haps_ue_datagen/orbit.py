"""Starlink orbit data (CelesTrak OMM JSON / TLE) -> SGP4 -> ECEF state, range, elevation.

Units: time UTC (numpy datetime64[ms]), distance m, velocity m/s, angles deg.
Frames: SGP4 outputs TEME. TEME -> ECEF(PEF) by R3(GMST) (Vallado et al. 2006,
"Revisiting Spacetrack Report #3", AIAA 2006-6753, sec. on TEME); polar motion
and UT1-UTC neglected (< ~0.5 km here, checked against skyfield in tests).
ECEF velocity: v_ecef = R3(GMST) v_teme - omega_E x r_ecef.
"""
import json
from dataclasses import dataclass

import numpy as np
import pymap3d as pm
from sgp4 import omm
from sgp4.api import Satrec

OMEGA_EARTH = 7.2921158553e-5  # rad/s, IERS Conventions 2010 nominal (for v_ecef only)
_UNIX_JD = 2440587.5


def parse_tle(path):
    """Return [(name, line1, line2)] from a 2- or 3-line TLE file (same rules as notebook)."""
    with open(path, "r") as f:
        lines = [ln.rstrip("\n") for ln in f]
    sats, i = [], 0
    while i < len(lines) - 1:
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            sats.append((f"NO_NAME_{i}", lines[i], lines[i + 1]))
            i += 2
            continue
        if i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            sats.append((lines[i].strip(), lines[i + 1], lines[i + 2]))
            i += 3
            continue
        i += 1
    return sats


def gst_from_jd_array(jd_full):
    """GMST [rad] (Meeus 1998 eq. 12.4, unchanged from notebook). jd_full is UT1≈UTC."""
    T = (jd_full - 2451545.0) / 36525.0
    gst_deg = (280.46061837 + 360.98564736629 * (jd_full - 2451545.0)
               + 0.000387933 * T**2 - (T**3) / 38710000.0)
    return np.deg2rad(np.mod(gst_deg, 360.0))


@dataclass
class OrbitRecord:
    sat_id: int        # NORAD catalog number
    name: str
    satrec: Satrec
    epoch: np.datetime64  # UTC


def _omm_fields(rec):
    f = {k: str(v) for k, v in rec.items()}
    if "." not in f["EPOCH"]:  # sgp4.omm expects fractional seconds
        f["EPOCH"] += ".000000"
    return f


def load_catalog(path):
    """OMM JSON (preferred) or TLE text -> [OrbitRecord]. Raises on malformed JSON."""
    out = []
    if path.endswith(".json"):
        with open(path) as fh:
            data = json.load(fh)
        for rec in data:
            sat = Satrec()
            omm.initialize(sat, _omm_fields(rec))
            out.append(OrbitRecord(int(rec["NORAD_CAT_ID"]), rec["OBJECT_NAME"], sat, _satrec_epoch(sat)))
    else:
        for name, l1, l2 in parse_tle(path):
            sat = Satrec.twoline2rv(l1, l2)
            out.append(OrbitRecord(int(sat.satnum), name, sat, _satrec_epoch(sat)))
    return out


def _satrec_epoch(sat):
    days = (sat.jdsatepoch - _UNIX_JD) + sat.jdsatepochF
    return np.datetime64(int(round(days * 86400e3)), "ms")


def validate_catalog(catalog, t_ref, max_age_days=3.0):
    """Split into (kept, rejected{sat_id: reason}). Rejects stale epochs, SGP4 init/propagation
    errors at t_ref, non-LEO mean motion and duplicate IDs (keeps newest epoch)."""
    t_ref = np.datetime64(t_ref, "ms")
    rejected, by_id = {}, {}
    for rec in catalog:
        age = abs((t_ref - rec.epoch) / np.timedelta64(1, "D"))
        if age > max_age_days:
            rejected[rec.sat_id] = f"epoch age {age:.2f} d > {max_age_days} d"
            continue
        if rec.satrec.error != 0:
            rejected[rec.sat_id] = f"sgp4 init error {rec.satrec.error}"
            continue
        jd, fr = _jd(np.array([t_ref]))
        e, r, _ = rec.satrec.sgp4_array(jd, fr)
        if e[0] != 0:
            rejected[rec.sat_id] = f"sgp4 error {int(e[0])} at t_ref"
            continue
        alt_km = np.linalg.norm(r[0]) - 6378.137
        if not 150 < alt_km < 2000:
            rejected[rec.sat_id] = f"altitude {alt_km:.0f} km not LEO"
            continue
        prev = by_id.get(rec.sat_id)
        if prev is not None:
            rejected[rec.sat_id] = "duplicate id (kept newest epoch)"
            if prev.epoch >= rec.epoch:
                continue
        by_id[rec.sat_id] = rec
    return list(by_id.values()), rejected


def time_grid(start_utc, duration_s, dt_s):
    start = np.datetime64(start_utc, "ms")
    n = int(round(duration_s / dt_s))
    return start + (np.arange(n) * dt_s * 1000).astype("timedelta64[ms]")


def _jd(times):
    """datetime64 UTC -> (jd, fr) split for SGP4 precision."""
    days = (times - np.datetime64("1970-01-01T00:00:00", "ms")) / np.timedelta64(1, "D")
    whole = np.floor(days)
    return _UNIX_JD + whole, days - whole


def propagate_ecef(satrec, times):
    """-> (r_ecef m (n,3), v_ecef m/s (n,3), err (n,)). Invalid samples are NaN."""
    jd, fr = _jd(times)
    e, r, v = satrec.sgp4_array(jd, fr)
    g = gst_from_jd_array(jd + fr)
    c, s = np.cos(g), np.sin(g)
    rot = lambda a: np.stack([a[:, 0] * c + a[:, 1] * s, -a[:, 0] * s + a[:, 1] * c, a[:, 2]], 1)
    r_e = rot(r) * 1e3
    v_e = rot(v) * 1e3 - np.cross([0.0, 0.0, OMEGA_EARTH], r_e)
    bad = e != 0
    r_e[bad] = np.nan
    v_e[bad] = np.nan
    return r_e, v_e, e


def look_angles(r_ecef, lat, lon, alt_m):
    """-> (distance m, elevation deg, azimuth deg) from a WGS84 geodetic site."""
    az, el, rng = pm.ecef2aer(r_ecef[:, 0], r_ecef[:, 1], r_ecef[:, 2], lat, lon, alt_m)
    return rng, el, az
