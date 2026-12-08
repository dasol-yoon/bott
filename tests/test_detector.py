import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, rotate

from bott.detector import Detector, fit_blur_sigma
from bott.legacy.physics_models import resample_to_angular_grid


def blob(shape, center, sigma):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return np.exp(-((y - center[0]) ** 2 + (x - center[1]) ** 2) / (2 * sigma ** 2))


def test_theta0_matches_legacy_resampler():
    rng = np.random.default_rng(1)
    P = gaussian_filter(rng.random((201, 201)), 2)
    d = Detector((40, 40), 1.0, (19.5, 19.5), oversample=8)
    np.testing.assert_allclose(d.resample(P, (0.37, 0.37)), resample_to_angular_grid(P, 0.37, (40, 40), 1.0), rtol=1e-10)


def test_intensity_conserved_inside_fov_for_any_theta():
    P = blob((301, 301), (150, 150), 25.0)          # well inside the field of view
    d = Detector((64, 64), 1.0, (31.5, 31.5))
    ref = P.sum()
    for th in [0, 17, -63, 90]:
        assert d.resample(P, (0.25, 0.25), th).sum() * 0.25 ** 2 / 1.0 == pytest.approx(ref * 0.25 ** 2, rel=1e-3)


def test_positive_theta_turns_pattern_ccw_displayed():
    P = blob((301, 301), (150, 150 + 60), 4.0)      # feature 60 px = 15 mrad to the right (+col)
    d = Detector((64, 64), 1.0, (31.5, 31.5))
    out = d.resample(P, (0.25, 0.25), 90)
    r, c = np.unravel_index(out.argmax(), out.shape)
    assert (r - 31.5, c - 31.5) == pytest.approx((-15, 0), abs=1.0)   # lands up (-row)


def test_single_interpolation_equals_literal_rotate_then_resample():
    P = gaussian_filter(np.random.default_rng(2).random((301, 301)), 6)
    d = Detector((48, 48), 1.0, (23.5, 23.5))
    th = 23.0
    lit = resample_to_angular_grid(rotate(P, th, reshape=False, order=3), 0.25, (48, 48), 1.0)
    one = d.resample(P, (0.25, 0.25), th)
    assert np.abs(one - lit).max() / lit.max() < 5e-3


def test_fractional_centre_and_anisotropic_sampling():
    P = blob((201, 211), (100, 105), 6.0)            # sim centre at (n//2) = (100, 105)
    d = Detector((40, 40), 1.0, (20.3, 18.6))
    out = d.resample(P, (0.3, 0.32))
    y, x = np.mgrid[:40, :40]
    com = ((out * y).sum() / out.sum(), (out * x).sum() / out.sum())
    assert com == pytest.approx((20.3, 18.6), abs=0.02)


def test_fit_blur_sigma_recovers_known_sigma():
    y, x = np.mgrid[:80, :80]
    disk = (np.hypot(y - 39.5, x - 39.5) <= 30).astype(float)
    for s in [0.5, 1.0, 1.5]:
        est, _ = fit_blur_sigma(gaussian_filter(disk, s), disk)
        assert est == pytest.approx(s, abs=0.05)


def test_gpu_path_matches_cpu():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no GPU")
    P = gaussian_filter(np.random.default_rng(3).random((3, 151, 151)), 3)
    d = Detector((30, 30), 1.0, (14.5, 14.5), blur_sigma_px=0.8)
    np.testing.assert_allclose(cp.asnumpy(d(cp.asarray(P), (0.3, 0.3), 31.0)), d(P, (0.3, 0.3), 31.0), rtol=1e-6, atol=1e-12)
