import os
import sys

import numpy as np
import pytest
from scipy.integrate import quad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from leo_haps_ue_datagen import fso_sat_haps as F  # noqa: E402


# Reference values produced once by the original notebook (pointing_error, C_FSO with B=1200 MHz,
# Dr=8 cm, legacy slant/cos path). The notebook returned NaN at (960 km, zenith 60 deg).
NB_POINTING = {300e3: (0.00035539326517870947, 1.4943027359806633),
               530e3: (0.00011390287943645536, 2.617316165460676),
               1e6: (3.199868492894528e-05, 4.789229836342433)}
NB_CFSO = {(300e3, 1.0): 12497438699.677868, (530e3, 0.0): 9607550705.734255, (604e3, 30.0): 7629396224.368599}


def test_pointing_error_matches_notebook():
    for L, (A0, phi0) in NB_POINTING.items():
        A, phi = F.pointing_error(L)
        assert np.isclose(A, A0, rtol=1e-12) and np.isclose(phi, phi0, rtol=1e-12)


@pytest.mark.parametrize("L,z", [(530e3, 0.0), (700e3, 30.0), (1e6, 50.0)])
def test_snr_pdf_normalised(L, z):
    gm = F.gamma_max(L, z)
    val, _ = quad(lambda g: F.snr_pdf(g, L, z), 0, gm, limit=500, points=[gm * 1e-6])
    assert np.isclose(val, 1.0, atol=1e-4)


def test_capacity_matches_notebook_where_notebook_is_finite():
    for (slant, z), ref in NB_CFSO.items():
        assert np.isclose(F.ergodic_capacity(slant, z, F.LEGACY_NOTEBOOK_PARAMS, "legacy"), ref, rtol=1e-4)


def test_capacity_finite_where_notebook_is_nan():
    slant, z = 960e3, 60.0  # elev 30 deg from HAPS to 550 km shell; notebook gave NaN here
    c = F.ergodic_capacity(slant, z, F.LEGACY_NOTEBOOK_PARAMS, "legacy")
    gm = F.gamma_max(F.link_length(slant, z, "legacy"), z)
    assert 0 < c < 1200e6 * np.log2(1 + gm)  # Jensen upper bound


def test_capacity_bounds_and_monotonic():
    L = np.linspace(500e3, 1500e3, 6)
    c = [F.ergodic_capacity(x, 0.0, path_mode="slant") for x in L]
    assert np.all(np.diff(c) < 0)
    for x, cc in zip(L, c):
        assert cc <= F.FSO_PARAMS["B"] * np.log2(1 + F.gamma_max(x, 0.0))


def test_path_modes():
    assert F.link_length(600e3, 60, "slant") == 600e3
    assert np.isclose(F.link_length(600e3, 60, "legacy"), 1200e3)
    with pytest.raises(ValueError):
        F.link_length(1, 0, "bad")


def test_vectorised_matches_quad():
    s = np.array([530e3, 700e3, 960e3])
    z = np.array([0.0, 30.0, 60.0])
    v = F.ergodic_capacity_vec(s, z, path_mode="slant")
    q = [F.ergodic_capacity(a, b, path_mode="slant") for a, b in zip(s, z)]
    assert np.allclose(v, q, rtol=1e-5)


def test_fso_mean_snr_matches_pdf():
    for L, z in [(530e3, 0.0), (960e3, 60.0)]:
        gm = F.gamma_max(L, z)
        num, _ = quad(lambda g: g * F.snr_pdf(g, L, z), 0, gm, limit=500)
        assert np.isclose(F.mean_snr(L, z), num, rtol=1e-4)
        assert F.mean_snr(L, z) <= gm
