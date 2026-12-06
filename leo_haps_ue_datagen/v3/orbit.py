"""Satellite positions for one v3 episode: (sat_xyz [T,S,3] m, sat_id [S]).

synthetic: circular orbits at leo_alt_m whose planes contain the HAPS zenith (every satellite passes
           overhead), random azimuth / phase / direction, Earth rotation ignored.
tle:       real TLE/OMM catalog propagated with the repo's SGP4 code (leo_haps_ue_datagen.orbit), shifted so
           look angles from the spherical-model HAPS equal those from the real WGS84 HAPS;
           the S satellites with the most slots above min_bh_elev_deg from the HAPS are kept.
extra_slots: positions continue that many slots after the episode (lookahead used only for the remaining
             service time); the satellite choice uses the episode slots only.
"""
import numpy as np
import pymap3d as pm

from leo_haps_ue_datagen import orbit as sgp4_orbit
from leo_haps_ue_datagen.v3.model_helpers import MU, RE, elevation, frame, haps


def synthetic(c, rng, extra_slots=0):
    r = RE + c.leo_alt_m
    omega = np.sqrt(MU / r**3)
    e, n, up = frame(c.lat_deg, c.lon_deg)
    # shortcut: mid-episode central angle uniform within the ground horizon (elevation 0 at the nadir);
    # upgrade to a Walker constellation if the visible-satellite count statistics matter.
    psi_max = np.arccos(RE / r)
    az = rng.uniform(0, 2 * np.pi, c.satellites)
    psi_mid = rng.uniform(-psi_max, psi_max, c.satellites)
    sign = rng.choice([-1.0, 1.0], c.satellites)
    t = (np.arange(c.slots + extra_slots) - (c.slots - 1) / 2) * c.dt_s   # centred on the episode itself
    psi = psi_mid[None, :] + sign[None, :] * omega * t[:, None]           # [T,S]
    d = np.cos(az)[:, None] * n + np.sin(az)[:, None] * e                  # [S,3] horizontal direction
    xyz = r * (np.cos(psi)[..., None] * up + np.sin(psi)[..., None] * d[None])
    return xyz, np.arange(c.satellites, dtype=np.int64)


def tle(c, path, start, max_epoch_age_days=3.0, extra_slots=0):
    times = sgp4_orbit.time_grid(start, (c.slots + extra_slots) * c.dt_s, c.dt_s)
    kept, _ = sgp4_orbit.validate_catalog(sgp4_orbit.load_catalog(str(path)), times[0], max_epoch_age_days)
    if len(kept) < c.satellites:
        raise ValueError(f'{len(kept)} valid satellites in {path}, need {c.satellites}')
    h = haps(c)
    # The model HAPS sits on a sphere, the real one on WGS84 (~20 km apart) with the same local ENU axes.
    # Shifting orbits by that offset keeps every HAPS->satellite range, elevation and azimuth exact.
    shift = h - np.array(pm.geodetic2ecef(c.lat_deg, c.lon_deg, c.haps_alt_m))
    xyz, ids, score = [], [], []
    for rec in kept:
        p, _, err = sgp4_orbit.propagate_ecef(rec.satrec, times)
        if np.any(err != 0):
            continue
        p = p + shift
        el = elevation(p, h, np.linalg.norm(p - h, axis=-1))[:c.slots]        # rank on the episode only
        xyz.append(p); ids.append(rec.sat_id); score.append((np.sum(el >= c.min_bh_elev_deg), el.max()))
    if len(xyz) < c.satellites:
        raise ValueError(f'only {len(xyz)} satellites propagate without SGP4 errors, need {c.satellites}')
    best = sorted(range(len(xyz)), key=lambda i: score[i], reverse=True)[:c.satellites]
    return np.stack([xyz[i] for i in best], axis=1), np.array([ids[i] for i in best], dtype=np.int64)
