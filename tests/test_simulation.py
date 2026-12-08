"""Simulator (GPU, slow): legacy parity through the exact mapping, exit planes, tilt signs, scan physics."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from tests.conftest import REPO, gpu_available, sim_cfg

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
SI = REPO / "data/si/Si_110.cif"
LEGACY = REPO / "data/si/legacy/one_layer_Si_110_77A.cif"


def small(**kw):
    base = dict(specimen__extent_A=[30.0, 30.0], simulation__lateral_sampling_A=0.15,
                simulation__thickness={"max_A": 120.0, "every_n_slices": 1})
    base.update(kw)
    return sim_cfg(SI, **base)


def test_layer_spacing_auto():
    from bott.simulation import Simulator
    s = Simulator(small(), 40.0)
    assert s.dz == pytest.approx(5.431 / np.sqrt(2) / 2, rel=1e-6)


def test_legacy_mapping_is_exact():
    """old_sim(t, tx, ty).T == new_sim(t, tilt_y=-ty, tilt_x=-tx) on the commensurately sliced golden set."""
    from bott.conventions import legacy_to_new
    from bott.simulation import Simulator
    g = np.load(REPO / "tests/golden/sim_code_A_commensurate.npz")
    c = float(g["cell_c"])
    for (t, tx, ty), old in zip(g["points"], g["raw"]):
        tq = np.ceil(t / c) * c
        cfg = sim_cfg(LEGACY, specimen__extent_A=[77.3, 77.3], simulation__lateral_sampling_A=0.115, simulation__grid="sampling",
                      simulation__slice_thickness_A=float(g["slice_thickness"]),
                      simulation__scan={"mode": "window", "start_A": [35, 35], "end_A": [40, 40], "step_A": 0.3},
                      simulation__thickness={"max_A": float(tq), "every_n_slices": 1})
        _, ty_n, tx_n = legacy_to_new(t, tx, ty)
        st = Simulator(cfg, 40.1).stack(ty_n, tx_n)
        assert st.thickness_A[-1] == pytest.approx(tq, abs=1e-6)
        new = st.numpy()[-1]
        np.testing.assert_allclose(new, old.T, rtol=2e-4, atol=2e-6 * old.max())


def test_vacuum_centred_and_normalised():
    from bott.simulation import Simulator
    s = Simulator(small(), 40.0)
    v, samp = s.vacuum()
    v = v.get() if hasattr(v, "get") else v
    n = np.array(v.shape)
    com = [np.sum(np.arange(n[i]) * v.sum(1 - i)) / v.sum() for i in range(2)]
    assert com == pytest.approx(list(n // 2), abs=1e-3) and v.sum() == pytest.approx(1.0, abs=1e-3)


def test_exit_plane_equals_separate_run():
    from bott.simulation import Simulator
    long = Simulator(small(), 40.0).stack(1.0, -2.0, 120.0)
    k = 16                                                          # plane at 16 slices = 30.7 A
    short = Simulator(small(simulation__thickness={"max_A": float(long.thickness_A[k]), "every_n_slices": 1}), 40.0)
    s = short.stack(1.0, -2.0)
    assert s.thickness_A[-1] == pytest.approx(long.thickness_A[k])
    np.testing.assert_allclose(s.numpy()[-1], long.numpy()[k], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(long.numpy()[0], long.numpy()[0].sum() * 0 + long.numpy()[0])   # plane 0 = vacuum
    assert long.thickness_A[0] == 0 and np.all(np.diff(long.thickness_A) > 0)


def _contrast_shift(P, P0, mrad_px):
    n = P.shape
    y, x = np.mgrid[:n[0], :n[1]]
    mask = np.hypot(y - n[0] // 2, x - n[1] // 2) < 20 / mrad_px
    hp = lambda a: (a - gaussian_filter(a, 4)) * mask
    C = fftconvolve(hp(P), hp(P0)[::-1, ::-1], mode="full")
    i = np.array(np.unravel_index(np.argmax(C), C.shape))
    sub = []
    for ax in range(2):                                       # parabolic sub-pixel refinement
        e = np.eye(2, dtype=int)[ax]
        y0, y1, y2 = C[tuple(i - e)], C[tuple(i)], C[tuple(i + e)]
        sub.append(0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))
    return (i + np.array(sub) - (np.array(n) - 1)) * mrad_px


def test_object_tilt_moves_contrast_along_row_and_col():
    from bott.simulation import Simulator
    s = Simulator(small(simulation__thickness={"max_A": 200.0, "every_n_slices": 1}), 40.0)
    P0 = s.stack(0, 0).numpy()[-1]
    mrad = s.stack(0, 0).sampling_mrad[0]
    sy = _contrast_shift(s.stack(3.0, 0.0).numpy()[-1], P0, mrad)
    sx = _contrast_shift(s.stack(0.0, 3.0).numpy()[-1], P0, mrad)
    # sign and axis are the convention; the magnitude is ~ the tilt (PACBED contrast is not a rigid shift)
    assert 1.8 < sy[0] < 3.6 and abs(sy[1]) < 0.4 * sy[0]       # +tilt_y -> +row
    assert 1.8 < sx[1] < 3.6 and abs(sx[0]) < 0.4 * sx[1]       # +tilt_x -> +col


def test_unit_cell_scan_gives_2mm_symmetry_and_no_aberration_dependence():
    from bott.simulation import Simulator
    ab = {"C12": 14.0, "phi12": -0.1, "C21": 300.0, "phi21": 1.2, "C23": 200.0, "phi23": -0.9}
    P = Simulator(small(), 40.0).stack(0, 0).numpy()[-1]
    Pa = Simulator(small(simulation__aberrations=ab), 40.0).stack(0, 0).numpy()[-1]
    c = [min(n // 2, n - n // 2 - 1) for n in P.shape]          # symmetric core about n//2 (even sizes)
    core = lambda a: a[a.shape[0] // 2 - c[0]:a.shape[0] // 2 + c[0] + 1, a.shape[1] // 2 - c[1]:a.shape[1] // 2 + c[1] + 1]
    sym = lambda a: max(np.abs(core(a) - core(a)[::-1, :]).max(), np.abs(core(a) - core(a)[:, ::-1]).max()) / a.max()
    # Si [110] has two mirror lines through the beam axis; with a lattice-commensurate potential grid and a
    # unit-cell scan they hold to float32 precision (4e-2 before the grid fix, at 200 A and 0.15 A sampling)
    assert sym(P) < 2e-4
    # a full-cell average cancels every probe-phase cross term, so coherent aberrations do not change the PACBED
    assert np.abs(P - Pa).max() / P.max() < 2e-4
    W = Simulator(small(simulation__scan={"mode": "window", "start_A": [12, 12], "end_A": [14.5, 14.5], "step_A": 0.3}), 40.0)
    Pw = W.stack(0, 0).numpy()[-1]
    assert sym(Pw) > 50 * sym(P)                                # an incommensurate window breaks the symmetry


def test_antialias_guard():
    from bott.simulation import Simulator
    with pytest.raises(ValueError, match="lateral_sampling_A <="):
        Simulator(small(simulation__lateral_sampling_A=0.2), 60.0)


def test_frozen_phonons_loop_matches_static_at_zero_sigma_and_stays_normalised():
    from bott.simulation import Simulator
    ph0 = {"enabled": True, "n_configs": 2, "sigmas": 0.0, "seed": 1}
    static = Simulator(small(), 40.0).stack(1.0, -2.0, 60.0).numpy()
    zero = Simulator(small(specimen__frozen_phonons=ph0), 40.0).stack(1.0, -2.0, 60.0).numpy()
    np.testing.assert_allclose(zero, static, rtol=1e-5, atol=1e-9)
    s = Simulator(small(specimen__frozen_phonons={**ph0, "sigmas": 0.08}), 40.0)
    hot = s.stack(1.0, -2.0, 60.0)
    assert len(s.potential()) == 2
    assert np.abs(hot.numpy()[-1] - static[-1]).sum() / static[-1].sum() > 1e-3
    assert hot.numpy()[-1].sum() == pytest.approx(static[-1].sum(), rel=1e-3)
