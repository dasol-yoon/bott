"""Round-10 PtyRAD readouts on synthetic objects: a tilted slab of atom columns in a deeper, noisy box."""
import importlib.util

import numpy as np
import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("rd10", REPO / "scripts/analysis/ptyrad_r10_readout.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)

DX, DZ = 0.15, 10.0


def slab(t_A=220.0, top_A=140.0, lean=(0.0, 0.0), noise=0.0, nz=50, n=160, seed=0):
    """Columns on a 3.84 x 2.72 A grid between top_A and top_A + t_A, sheared by lean (mrad), plus white noise."""
    y, x = np.mgrid[:n, :n] * DX
    z = (np.arange(nz) + 0.5) * DZ
    zm = top_A + t_A / 2
    out = []
    for zz in z:
        dy, dx = np.tan(np.array(lean) * 1e-3) * (zz - zm)
        lat = (0.5 + 0.5 * np.cos(2 * np.pi * (y - dy) / 3.84)) ** 4 * (0.5 + 0.5 * np.cos(2 * np.pi * (x - dx) / 2.72)) ** 4
        frac = np.clip(min(zz + DZ / 2, top_A + t_A) - max(zz - DZ / 2, top_A), 0, DZ) / DZ
        out.append(frac * lat)
    return np.array(out) + noise * np.random.default_rng(seed).standard_normal((nz, n, n))


@pytest.mark.parametrize("noise", [0.0, 0.1, 0.2])
def test_thickness_is_read_despite_slices_that_are_not_empty(noise):
    r = rd.readout(slab(noise=noise), DX, DZ)
    assert r["thickness_A"] == pytest.approx(220.0, abs=10.0)
    assert r["contained"]


def test_thickness_reaching_the_box_edge_is_flagged():
    r = rd.readout(slab(t_A=380.0, top_A=-100.0, noise=0.1), DX, DZ)
    assert not r["contained"] and r["touches"] == ["top"]


@pytest.mark.parametrize("noise", [0.0, 0.1, 0.3])
@pytest.mark.parametrize("lean", [(0.0, 0.0), (2.0, -3.0), (-0.5, 0.3)])
def test_lean_is_read_with_its_sign_and_size(lean, noise):
    r = rd.readout(slab(lean=lean, noise=noise), DX, DZ)
    assert r["lean_mrad"] == pytest.approx(list(lean), abs=0.15)


def test_lean_on_a_rotated_lattice():
    from scipy.ndimage import rotate
    obj = rotate(slab(lean=(0.0, 2.0), n=220), 30, axes=(1, 2), reshape=False, order=1)[:, 35:185, 35:185]
    r = rd.readout(obj, DX, DZ)                                  # +x turned 30 deg counter-clockwise as displayed
    assert r["lean_mrad"] == pytest.approx([-1.0, 1.732], abs=0.2)


def test_spread_separates_straight_from_bent_columns():
    assert max(rd.readout(slab(lean=(2.0, -3.0), noise=0.1), DX, DZ)["lean_spread_mrad"]) < 0.3
    a, b = slab(lean=(3.0, 0.0)), slab(lean=(-3.0, 0.0))
    bent = np.concatenate([a[:25], b[25:]])                      # leans one way above the middle, the other below
    assert rd.readout(bent, DX, DZ)["lean_spread_mrad"][0] > 2.0


def _slab(T, top_brightness, blur, box=600, dz=10, z0=100):
    """Depth profile of a slab whose brightness rises from top_brightness to 1 at the bottom, with blurred edges."""
    from scipy.special import erf
    z = (np.arange(box // dz) + 0.5) * dz
    u = np.clip((z - z0) / T, 0, 1)
    p = (top_brightness + (1 - top_brightness) * u ** 2) * 0.5 * (erf((z - z0) / blur / 2 ** .5)
                                                                  - erf((z - z0 - T) / blur / 2 ** .5))
    return p / p.max()


@pytest.mark.parametrize("T", [200, 380])
@pytest.mark.parametrize("bright", [1, 0.6, 0.4, 0.25])
@pytest.mark.parametrize("blur", [20, 40])
def test_thickness_of_an_unevenly_bright_slab(T, bright, blur):
    t, b = rd.edges(_slab(T, bright, blur), 10)
    assert abs((b - t) / T - 1) < 0.10


def test_edges_equal_the_fwhm_when_evenly_bright():
    p = _slab(380, 1, 20)
    assert np.allclose(rd.edges(p, 10), rd.fwhm(p, 10), atol=2)


def test_edges_none_where_the_profile_never_falls():
    p = np.r_[np.ones(30), np.zeros(20)]
    t, b = rd.edges(p, 10)
    assert t is None and b is not None
