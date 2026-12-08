import numpy as np
import pytest

from bott.experiment import FLIPS, bf_disk, crop_about, load_experiment, load_pattern, remove_dead_pixels


def disk(n, r, c, blur=1.0):
    from scipy.ndimage import gaussian_filter
    y, x = np.mgrid[:n, :n]
    return gaussian_filter((np.hypot(y - c[0], x - c[1]) <= r).astype(float), blur)


def test_bf_disk_radius_centre_and_hot_pixel():
    img = disk(128, 30.0, (63.3, 64.1))
    r, c = bf_disk(img)
    assert r == pytest.approx(30.0, abs=0.6) and c == pytest.approx((63.3, 64.1), abs=0.05)
    img[5, 5] = 50.0                                   # hot pixel: legacy threshold collapses, robust does not
    assert bf_disk(img, robust=True)[0] == pytest.approx(30.0, abs=0.6)
    assert bf_disk(img, robust=False)[0] < 5


def test_flips_on_asymmetric_image():
    a = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(FLIPS["transpose"](a), a.T) and np.array_equal(FLIPS["ud"](a)[0], a[-1])
    assert np.array_equal(FLIPS["antitranspose"](a), a[::-1, ::-1].T)
    assert np.array_equal(FLIPS["rot180"](FLIPS["rot180"](a)), a)


def test_crop_keeps_fractional_centre():
    a = np.arange(100.0).reshape(10, 10)
    c, cc = crop_about(a, (4.7, 5.2), (6, 6))
    assert c.shape == (6, 6) and cc == pytest.approx((4.7 - 2, 5.2 - 3))  # starts at round(2.2)=2, round(2.7)=3
    with pytest.raises(ValueError):
        crop_about(a, (1.0, 1.0), (6, 6))


def test_dead_pixel_removal():
    img = disk(64, 20, (31.5, 31.5)) * 100; img[10, 40] = 5000; img[50, 3] = -300
    out, n = remove_dead_pixels(img, 10)
    assert n == 2 and out[10, 40] < 200 and out[50, 3] > -1


def test_hdf5_4d_mean_and_tif(tmp_path):
    h5py = pytest.importorskip("h5py"); import tifffile
    rng = np.random.default_rng(0); d = rng.random((6, 5, 16, 16)).astype(np.float32)
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["datacube_root/datacube/data"] = d
    m = load_pattern({"path": str(tmp_path / "x.h5"), "key": "datacube_root/datacube/data"})
    np.testing.assert_allclose(m, d.astype(np.float64).mean((0, 1)), rtol=1e-6)
    np.testing.assert_allclose(load_pattern(str(tmp_path / "x.h5")), m)          # key auto-detected
    tifffile.imwrite(tmp_path / "x.tif", m.astype(np.float32))
    np.testing.assert_allclose(load_pattern(str(tmp_path / "x.tif")), m, rtol=1e-6)


def test_load_experiment_end_to_end(tmp_path):
    vac = disk(128, 30.03, (63.6, 63.4)); pat = vac * 0.7 + 0.01
    np.save(tmp_path / "p.npy", pat); np.save(tmp_path / "v.npy", vac)
    cfg = {"experiment": {"pattern": {"path": str(tmp_path / "p.npy"), "key": None},
                          "vacuum": {"path": str(tmp_path / "v.npy"), "key": None},
                          "preprocess": {"flip": "none", "dead_pixels": {"method": "none"}, "center": "auto", "crop": [80, 80]}},
           "calibration": {"convergence_angle_mrad": 30.0, "sampling": {"method": "bf_disk", "threshold": 0.5, "robust": True}}}
    e = load_experiment(cfg)
    assert e.shape == (80, 80) and e.mrad_per_px == pytest.approx(0.999, abs=0.02)
    assert e.center_px == pytest.approx((63.6 - 24, 63.4 - 24), abs=0.05)
