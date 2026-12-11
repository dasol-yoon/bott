"""Empty slices above a PtyRAD object, with the probe moved back, must leave the diffraction patterns unchanged at any tilt."""
import importlib.util

import numpy as np
import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("pc", REPO / "scripts/survey/ptyrad_pad_checkpoint.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

N, DX, DZ, LAM = 96, 0.15, 10.0, 0.0196875


def pattern(obj, probe, tilt):
    H = pc.propagator(N, DX, DZ, LAM, tilt)
    w = probe
    for t in obj:
        w = np.fft.ifft2(np.fft.fft2(w * t) * H)
    return np.abs(np.fft.fft2(w)) ** 2


@pytest.mark.parametrize("tilt", [(0.0, 0.0), (-26.1, -0.8)])
def test_patterns_are_unchanged(tilt):
    rng = np.random.default_rng(0)
    x = np.arange(N) - N // 2
    probe = np.exp(-(x[:, None] ** 2 + x[None] ** 2) / 60.0).astype(complex)
    obj = np.exp(1j * 0.2 * rng.random((12, N, N)))
    obj2 = np.concatenate([np.ones((3, N, N)), obj])
    a = pattern(obj, probe, tilt)
    b = pattern(obj2, pc.shift_probe(probe, 3 * DZ, DX, LAM, tilt), tilt)
    assert np.allclose(a, b, rtol=0, atol=1e-9 * a.max())
    if tilt[0]:                                                   # what obj_z_recenter does: no tilt on the probe
        c = pattern(obj2, pc.shift_probe(probe, 3 * DZ, DX, LAM, (0.0, 0.0)), tilt)
        assert np.abs(np.sqrt(a) - np.sqrt(c)).sum() > 0.02 * np.sqrt(a).sum()


def test_checkpoint_gets_empty_slices_on_top(tmp_path):
    h5py = pytest.importorskip("h5py")
    src, out = tmp_path / "a.hdf5", tmp_path / "b.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(src, "w") as f:
        t, m = f.create_group("optimizable_tensors"), f.create_group("model_attributes")
        t["obja"] = 1 + 0.01 * rng.random((1, 5, 20, 20)).astype("f4")
        t["objp"] = rng.random((1, 5, 20, 20)).astype("f4")
        t["probe"] = rng.random((2, 16, 16)).astype("c8")
        t["obj_tilts"] = np.array([[-20.0, 1.0]], "f4")
        t["slice_thickness"] = np.float32(DZ)
        m["dx"], m["lambd"] = np.float32(DX), np.float32(LAM)
    pc.pad(src, out, 2)
    with h5py.File(src) as f, h5py.File(out) as g:
        a, b = f["optimizable_tensors"], g["optimizable_tensors"]
        assert b["objp"].shape == (1, 7, 20, 20) and b["objp"].dtype == a["objp"].dtype
        assert np.all(b["objp"][:, :2] == 0) and np.all(b["obja"][:, :2] == 1)
        assert np.array_equal(b["objp"][:, 2:], a["objp"][()])
        assert np.abs(b["probe"][()]).sum() > 0 and not np.allclose(b["probe"][()], a["probe"][()])
