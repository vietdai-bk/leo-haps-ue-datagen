"""Shared math for the v3 parameter modules (`from ...model_helpers import *`).

Geometry is a spherical Earth (radius RE) with a local East/North/Up frame at (lat, lon).
Helpers that receive the whole Config only read the fields audit_parameters.HELPER_READS lists.
"""
import numpy as np
from scipy.special import erf

from leo_haps_ue_datagen.v3.config import C, FIVEQI, KB, MU, RE, T0

__all__ = ['C', 'KB', 'T0', 'RE', 'MU', 'FIVEQI', 'LOS', 'erf', 'frame', 'haps', 'ground', 'elevation', 'upa',
           'ar1', 'rst', 'fso_integral']

# LOS probability [%] at elevation 10, 20, ..., 90 deg: 3GPP TR 38.811 Table 6.6.1-1.
LOS = {
    'dense_urban': np.array([28.2, 33.1, 39.8, 46.8, 53.7, 61.2, 73.8, 82.0, 98.1]),
    'urban': np.array([24.6, 38.6, 49.3, 61.3, 72.6, 80.5, 91.9, 96.8, 99.2]),
    'suburban': np.array([78.2, 86.9, 91.9, 92.9, 93.5, 94.0, 94.9, 95.2, 99.8]),
    'los': np.full(9, 100.0),                             # always line of sight (free-space model)
}


def frame(lat_deg, lon_deg):
    """Unit (east, north, up) vectors in Earth-fixed coordinates."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    return east, np.cross(up, east), up


def haps(c):
    return (RE + c.haps_alt_m) * frame(c.lat_deg, c.lon_deg)[2]


def ground(east_m, north_m, c):
    """Local tangent-plane (east, north) offsets from the HAPS nadir, projected onto the sphere."""
    e, n, up = frame(c.lat_deg, c.lon_deg)
    east_m, north_m = np.asarray(east_m, float), np.asarray(north_m, float)
    p = RE * up + east_m[..., None] * e + north_m[..., None] * n
    return RE * p / np.linalg.norm(p, axis=-1, keepdims=True)


def elevation(p_tx, p_rx, d):
    """Elevation [deg] of p_tx seen from p_rx (local up = radial direction at p_rx)."""
    p_tx, p_rx = np.asarray(p_tx, float), np.asarray(p_rx, float)
    up = p_rx / np.linalg.norm(p_rx, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(np.sum((p_tx - p_rx) * up, axis=-1) / d, -1, 1)))


def upa(c, mu, nu):
    """Half-wavelength UPA steering exp[-j pi (m mu + n nu)]; element k = n*nx + m (m along east)."""
    m = np.tile(np.arange(c.nx), c.ny)
    n = np.repeat(np.arange(c.ny), c.nx)
    mu, nu = np.asarray(mu, float)[..., None], np.asarray(nu, float)[..., None]
    return np.exp(-1j * np.pi * (m * mu + n * nu))


def ar1(rng, shape, rho, complex_=False):
    """Stationary unit-variance AR(1) along axis 0: z_t = rho z_{t-1} + sqrt(1-rho^2) e_t.
    Complex draws are CN(0, 1). Draw order (one innovation block per step) is part of the
    seeded contract: changing it changes every dataset."""
    def draw():
        if complex_:
            return (rng.standard_normal(shape[1:]) + 1j * rng.standard_normal(shape[1:])) / np.sqrt(2)
        return rng.standard_normal(shape[1:])
    z = np.empty(shape, np.complex128 if complex_ else np.float64)
    z[0] = draw()
    s = np.sqrt(1 - rho * rho)
    for t in range(1, shape[0]):
        z[t] = rho * z[t - 1] + s * draw()
    return z.astype(np.complex64 if complex_ else np.float32)


def rst(mask, dt_s):
    """Remaining service time along axis 0 -> (oracle_s float32, censored bool).
    oracle = length of the contiguous available run from t to its end (t included) x dt, 0 when unavailable;
    censored = the run reaches the last slot, so oracle is only a lower bound."""
    mask = np.asarray(mask, bool)
    T = mask.shape[0]
    left = np.zeros(mask.shape, np.int64)
    cens = np.zeros(mask.shape, bool)
    left[-1], cens[-1] = mask[-1], mask[-1]
    for t in range(T - 2, -1, -1):
        left[t] = np.where(mask[t], left[t + 1] + 1, 0)
        cens[t] = mask[t] & cens[t + 1]
    return (left * dt_s).astype(np.float32), cens


_GL_X, _GL_W = np.polynomial.legendre.leggauss(256)
_GL_Z, _GL_W = (_GL_X + 1) / 2, _GL_W / 2


def fso_integral(gamma_max, phi2, bw_hz):
    """Ergodic FSO capacity B * int_0^1 log2(1 + gamma_max z^(2/phi2)) dz (pointing-error CDF substitution),
    Gauss-Legendre 256 points. Same model as leo_haps_ue_datagen.fso_sat_haps.ergodic_capacity_vec."""
    g = np.asarray(gamma_max, float)[..., None]
    e = 2.0 / np.asarray(phi2, float)[..., None]
    return bw_hz * np.sum(_GL_W * np.log2(1 + g * _GL_Z ** e), axis=-1)
