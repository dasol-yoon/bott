"""theta convention, end to end: rotating the atoms == rotating the upright crystal's pattern (and its tilt).

A crystal turned by theta (atoms rotated in the box, BOTT sense) and tilted by tau_D in the detector frame must give
the same PACBED as the upright crystal tilted by tau_C = R(-theta) tau_D whose pattern is then rotated by +theta
(bott.forward). The rotated crystal is not periodic in the box, so it is averaged over a larger window and the
match is approximate; the opposite sign of theta (and of the tilt rotation) must be clearly worse.
"""
import numpy as np
import pytest

from tests.conftest import REPO, gpu_available, sim_cfg

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
THETA, TAU_D, T = 30.0, (2.0, -1.0), 100.0


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


@pytest.fixture(scope="module")
def patterns():
    from bott.conventions import detector_to_crystal_tilt
    from bott.detector import Detector
    from bott.simulation import Simulator
    base = dict(specimen__extent_A=[46.0, 46.0], simulation__lateral_sampling_A=0.12,
                simulation__thickness={"max_A": T, "every_n_slices": 1})
    det = Detector((64, 64), 1.0, (31.5, 31.5), oversample=4)
    up = Simulator(sim_cfg(REPO / "data/si/Si_110.cif", **base), 50.0)
    out = {}
    for s in (+1, -1):
        st = up.stack(*detector_to_crystal_tilt(*TAU_D, s * THETA), T)
        out[s] = _np(det(st.patterns[-1:], st.sampling_mrad, s * THETA))[0]
    rot = Simulator(sim_cfg(REPO / "data/si/Si_110.cif", **base, simulation__scan={
        "mode": "window", "start_A": [17.0, 17.0], "end_A": [29.0, 29.0], "step_A": 0.4}), 50.0, rotate_atoms_deg=THETA)
    st = rot.stack(*TAU_D, T)
    out["atoms"] = _np(det(st.patterns[-1:], st.sampling_mrad, 0.0))[0]
    return out


def _hp(P):
    from scipy.ndimage import gaussian_filter
    return P - gaussian_filter(P, 3)


def test_pattern_rotation_matches_atom_rotation(patterns):
    ref = patterns["atoms"]
    d = {s: np.abs(patterns[s] - ref).sum() / ref.sum() for s in (+1, -1)}
    c = {s: np.corrcoef(_hp(patterns[s]).ravel(), _hp(ref).ravel())[0, 1] for s in (+1, -1)}
    print(f"relative L1: +theta {d[1]:.4f}, -theta {d[-1]:.4f}; high-pass corr: +theta {c[1]:.3f}, -theta {c[-1]:.3f}")
    assert d[1] < 0.05
    assert d[1] < 0.5 * d[-1]
    assert (1 - c[1]) < 0.2 * (1 - c[-1])                              # measured 6e-4 vs 1e-2
