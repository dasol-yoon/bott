"""The slice-lean tilt readout of scripts/calibrate/mep_reference.py must not be driven by a few surface slices.

On the Si 1758 reconstructions the outermost one or two slices (low signal, at the entrance and exit surfaces) jump by
~0.35 A in the registration; a least-squares slope over all slices then reads -0.98 mrad where the other 21 slices
show -0.33 mrad.
"""
import sys

import numpy as np

from tests.conftest import REPO

sys.path.insert(0, str(REPO / "scripts" / "calibrate"))
from mep_reference import lean_tilt  # noqa: E402


def test_lean_tilt_recovers_slope_and_ignores_surface_outliers():
    z = np.arange(-110.0, 111.0, 10.0)                       # 23 slices, A
    true = (-0.3e-3, 0.5e-3)                                  # rad
    d = np.stack([np.tan(true[0]) * z, np.tan(true[1]) * z], 1)
    clean = lean_tilt(z, d)
    assert np.allclose(clean["tilt_mrad"], [-0.3, 0.5], atol=1e-6)
    bad = d.copy()
    bad[-2:, 0] -= 0.35                                       # two exit-surface slices jump by 0.35 A along y
    out = lean_tilt(z, bad)
    assert abs(out["tilt_mrad"][0] - (-0.3)) < 0.05           # robust slope barely moves
    assert out["tilt_lsq_mrad"][0] < -0.6                     # the least-squares slope is pulled far off
    assert np.allclose(out["tilt_mrad"][1], 0.5, atol=1e-6)
