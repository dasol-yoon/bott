"""ForwardModel (GPU, slow) on a small synthetic experiment."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tests.conftest import REPO, gpu_available, sim_cfg

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
SI = REPO / "data/si/Si_110.cif"


def setup(blur="none", mode="vacuum_calibrated", theta=0.0):
    from bott.experiment import ExpData
    from bott.forward import ForwardModel
    from bott.config import deep_merge
    cfg = sim_cfg(SI, specimen__extent_A=[30.0, 30.0], simulation__lateral_sampling_A=0.15,
                  simulation__thickness={"max_A": 120.0, "every_n_slices": 1})
    cfg = deep_merge(cfg, {"postprocess": {"detector_blur": blur, "intensity": {"mode": mode, "scale": 1000.0}}})
    y, x = np.mgrid[:48, :48]
    vac = gaussian_filter((np.hypot(y - 23.3, x - 23.6) <= 30 / 1.0).astype(float), 0.8) * 5e4
    exp = ExpData(pattern=vac * 0.9, vacuum=vac, mrad_per_px=1.0, center_px=(23.3, 23.6))
    return ForwardModel(cfg, exp)


def test_interpolation_hits_planes_and_is_between():
    fm = setup()
    P, t = fm.stack(1.0, -1.0, 0.0, 60.0)
    k = 10
    np.testing.assert_allclose(fm.pattern(t[k], 1.0, -1.0), P[k], rtol=1e-9)
    mid = fm.pattern(0.5 * (t[k] + t[k + 1]), 1.0, -1.0)
    np.testing.assert_allclose(mid, 0.5 * (P[k] + P[k + 1]), rtol=1e-9)
    assert fm.n_sim == 1                                   # all three calls reused one simulation


def test_vacuum_calibration_units():
    fm = setup()
    tgt = fm.target()
    assert tgt.sum() == pytest.approx(0.9 * fm.sim_vacuum().sum() * 1000, rel=1e-9)
    P0, _ = fm.stack(0, 0, 0, 5.0)
    assert P0[0].sum() == pytest.approx(fm.sim_vacuum().sum() * 1000, rel=1e-6)   # plane 0 = vacuum


def test_auto_blur_recovers_detector_blur():
    fm = setup()
    sv = fm.sim_vacuum(blurred=False)
    fm.exp.vacuum = gaussian_filter(sv, 0.9) * 123.0
    s, _ = fm.fit_blur()
    assert s == pytest.approx(0.9, abs=0.05)


def test_theta_rotates_tilt_into_crystal_frame():
    """A crystal turned by theta with detector tilt tau_D uses crystal tilt R(-theta) tau_D (cache key)."""
    fm = setup()
    fm.pattern(50.0, 0.0, 2.0, 90.0)
    (key,) = list(fm._cache.keys())
    assert key == pytest.approx((2.0, 0.0), abs=1e-9)


def test_sim_vacuum_sits_on_the_vacuum_disk_centre():
    import dataclasses
    from bott.detector import Detector
    from bott.forward import ForwardModel
    fm = setup()
    exp = dataclasses.replace(fm.exp, vacuum_center_px=(23.1, 23.95))
    fm2 = ForwardModel(fm.cfg, exp)
    vac, samp = fm2.sim.vacuum()
    ref = Detector(exp.shape, 1.0, (23.1, 23.95), oversample=fm2.det.os).resample(vac, samp, 0.0)
    np.testing.assert_allclose(fm2.sim_vacuum(blurred=False), ref.get() if hasattr(ref, "get") else ref, rtol=1e-9)
    assert not np.allclose(fm2.sim_vacuum(blurred=False), fm.sim_vacuum(blurred=False), rtol=1e-3)
