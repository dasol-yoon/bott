import numpy as np
import pytest
from scipy.ndimage import rotate

from bott import conventions as cv


def test_object_tilt_matches_quanpty_swap_and_sign():
    # identical to quanpty tests/simulation/test_probe.py::test_ptyrad_object_tilt_converts_to_abtem_beam_tilt_with_swap_and_sign
    assert cv.object_tilt_to_abtem(3.0, -7.0) == (7.0, -3.0)


def test_object_tilt_parity_with_quanpty_if_installed():
    probe = pytest.importorskip("quanpty.simulation.probe")
    for t in [(3.0, -7.0), (0.5, 2.25), (-1.0, 0.0)]:
        assert cv.object_tilt_to_abtem(*t) == probe._ptyrad_tilt_to_abtem(list(t))


def test_rotation_positive_is_ccw_displayed():
    R = cv.rotation_matrix(90)
    np.testing.assert_allclose(R @ [0, 5], [-5, 0], atol=1e-12)   # right -> up
    np.testing.assert_allclose(R @ [5, 0], [0, 5], atol=1e-12)    # down  -> right


def test_rotation_matches_scipy_ndimage_rotate_sense():
    a = np.zeros((41, 41)); a[20, 32] = 1.0                       # 12 px right of centre
    b = rotate(a, 30, reshape=False, order=1)
    com = np.array(np.unravel_index(b.argmax(), b.shape)) - 20
    np.testing.assert_allclose(com, cv.rotation_matrix(30) @ [0, 12], atol=1.0)


def test_tilt_frame_round_trip_and_zero_theta():
    for th in [0, 30, -8, 93.2]:
        ty, tx = cv.detector_to_crystal_tilt(1.0, 2.5, th)
        np.testing.assert_allclose(cv.crystal_to_detector_tilt(ty, tx, th), (1.0, 2.5), atol=1e-12)
    assert cv.detector_to_crystal_tilt(1.0, 2.5, 0) == pytest.approx((1.0, 2.5))
    # theta = 90: a crystal turned CCW by 90 deg with detector tilt along +col needs crystal tilt along +row
    np.testing.assert_allclose(cv.detector_to_crystal_tilt(0.0, 1.0, 90), (1.0, 0.0), atol=1e-12)


def test_legacy_mapping():
    assert cv.legacy_to_new(200, 3.0, -2.0) == (200.0, 2.0, -3.0)


def test_abtem_to_yx_is_transpose():
    a = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(cv.abtem_to_yx(a), a.transpose(0, 2, 1))
