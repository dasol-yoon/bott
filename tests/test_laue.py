"""Laue-arc tilt initialisation (bott/laue.py)."""
import numpy as np
import pytest

from bott import laue
from tests.conftest import REPO, gpu_available

SHAPE, CEN, R = (80, 80), (39.5, 40.0), 30.0


def disk_with(extra):
    rr, cc = np.indices(SHAPE, dtype=float)
    r = np.hypot(rr - CEN[0], cc - CEN[1])
    base = np.where(r < R, 1000.0, 20.0 * np.exp(-(r - R) / 8))
    return base * (1 + extra)


def arcs(c, radii=(4, 7, 11, 16, 22), width=0.7, sector=None):
    rr, cc = np.indices(SHAPE, dtype=float)
    rc = np.hypot(rr - c[0], cc - c[1])
    out = sum(0.3 * np.exp(-0.5 * ((rc - q) / width) ** 2) for q in radii)
    if sector is not None:                                   # only part of each circle visible, as in a real pattern
        ang = np.arctan2(rr - c[0], cc - c[1])
        out = out * (np.cos(ang - sector) > 0.2)
    return out


@pytest.mark.parametrize("c", [(39.5 + 3.2, 40.0 - 5.1), (39.5 - 12.0, 40.0 + 8.4), (39.5 + 24.0, 40.0 - 9.0)])
def test_concentric_arcs_centre_recovered(c):
    img = disk_with(arcs(c, sector=np.arctan2(CEN[0] - c[0], CEN[1] - c[1])))
    got, _ = laue.zone_axis_position(img, CEN, R, method="laue")
    true = np.asarray(c) - CEN
    assert np.hypot(*(got - true)) < 0.75 + 0.02 * np.hypot(*true)          # centres near the crop edge: ~1 px


def test_bf_disk_edge_alone_does_not_pull_the_centre():
    """Without arcs the disk edge (a circle about the origin) is masked: the score stays low everywhere."""
    hp, mask = laue.prepare(disk_with(0.0), CEN, R)
    assert laue.concentric_score(hp, mask, CEN) < 0.05


def test_symmetry_centre_recovered():
    rng = np.random.default_rng(0)
    c = (39.5 + 6.5, 40.0 - 4.0)
    rr, cc = np.indices(SHAPE, dtype=float)
    f = rng.normal(size=(12,))
    k = rng.normal(size=(12, 2)) * 0.6
    tex = sum(np.cos(k[i, 0] * (rr - c[0]) + k[i, 1] * (cc - c[1])) * f[i] for i in range(12))   # even about c
    img = disk_with(0.05 * tex)
    got, _ = laue.zone_axis_position(img, CEN, R, method="symmetry")
    assert np.hypot(*(got - (np.asarray(c) - CEN))) < 0.6


def test_significance_edge_counts_the_circular_search_boundary():
    """The symmetry map is NaN outside a circular search region; a maximum on that circle is not a found centre."""
    yy, xx = np.indices((81, 81)) - 40.0
    S = np.where(np.hypot(yy, xx) <= 38, 0.0, np.nan)
    rng = np.random.default_rng(1)
    S = S + 0.01 * rng.normal(size=S.shape)
    edge_peak = S.copy(); edge_peak[40, 78] = 1.0
    mid_peak = S.copy(); mid_peak[45, 35] = 1.0
    assert laue.significance(edge_peak)[1] <= 1
    assert laue.significance(mid_peak)[1] >= 30


def test_prominence_separates_one_isolated_peak_from_competing_ones():
    yy, xx = np.indices((61, 61), dtype=float)
    rng = np.random.default_rng(2)
    noise = 0.05 * rng.normal(size=yy.shape)
    bump = lambda y, x, a: a * np.exp(-0.5 * ((yy - y) ** 2 + (xx - x) ** 2) / 2.0 ** 2)
    z1, _, p1 = laue.significance(noise + bump(30, 30, 1.0))
    z2, _, p2 = laue.significance(noise + bump(30, 30, 1.0) + bump(12, 45, 0.95))
    assert p1 > 3 and p2 < 1.2 and z2 > laue.Z_MIN              # z alone cannot tell them apart


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("tilt", [(0.695, 3.939), (3.939, -0.695)])
def test_symmetry_sign_against_phonon_forward_model(tilt):
    """The 2-fold symmetry centre of a simulated (frozen-phonon, 400 A) pattern sits at SIGN * (tilt_y, tilt_x) in the
    detector frame; -tilt is ~8 mrad away. Static patterns lack the Kikuchi texture the estimator reads, and the
    concentric-arc estimator flips with a 0.05 px change of the centre, so neither fixes the sign
    (docs/reports/2026-12-08-bott-round7-report)."""
    from bott.config import load_config
    from bott.pipeline import Problem
    cfg = load_config(REPO / "configs/si_1758.yaml", ["simulation.engine=cupy", "simulation.thickness.max_A=410",
                                                      "bo.params.thickness_A=[20,410]",
                                                      "specimen.frozen_phonons.enabled=true",
                                                      "specimen.frozen_phonons.sigmas=0.076"])
    pr = Problem(cfg)
    P, t = pr.fm.stack(*tilt, 94.21, t_stop=410)
    img = P[int(np.argmin(abs(t - 400)))]
    ty, tx, info = laue.estimate_tilt(img, pr.fm.det.center, 30.0 / pr.fm.det.s, pr.fm.det.s, method="symmetry")
    assert np.hypot(ty - tilt[0], tx - tilt[1]) < 1.0
    assert info["edge_steps"] >= laue.EDGE_PX
