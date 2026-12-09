"""Round-9 initialisation in the pipeline: bo.tilt_init = bfdf, bo.thickness_init = ibf, simulation.window_px = auto,
and the exact-engine thickness polish. Real 1758 data for the seed and the I_BF range; a self-generated target for the
candidate screen."""
import dataclasses

import numpy as np
import pytest

from bott.config import load_config
from tests.conftest import REPO, gpu_available

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
TABLE = REPO / "data/si/ibf_curves_si110_300kV_30mrad.npz"
BOTT_R7_1758 = (2.113, 4.799, 222.7)             # round-7 BOTT tilt (mrad) and thickness (A) of 1758


def test_bfdf_seed_and_ibf_range_on_1758():
    from bott import initial_guess as ig
    from bott.pipeline import Problem
    cfg = load_config(REPO / "configs/si_1758.yaml", [
        "bo.tilt_init=bfdf", "bo.tilt_init_halfwidth_mrad=6", "bo.tilt_init_fallback_mrad=50",
        "bo.params.tilt_y_mrad=[-50,50]", "bo.params.tilt_x_mrad=[-50,50]",
        "bo.thickness_init=ibf", f"bo.thickness_init_ibf.path={TABLE}", "bo.thickness_init_ibf.offset=0.019",
        "bo.params.thickness_A=[10,1500]", "simulation.thickness.max_A=1500",
        "simulation.engine=cupy", "simulation.window_px=auto"])
    pr = Problem(cfg)
    ti, th = pr.tilt_init, pr.thickness_init
    assert ti["method"] == "bfdf" and ti["mode"] == "seed" and ti["used"]
    seed = np.array([ti["tilt_y_mrad"], ti["tilt_x_mrad"]])
    assert np.hypot(*(seed - BOTT_R7_1758[:2])) < 3.5                  # round 8: every seed within 3.3 mrad of BOTT
    for k in ("tilt_y_mrad", "tilt_x_mrad"):
        lo, hi = pr.bounds[pr.names.index(k)]
        assert hi - lo == pytest.approx(12.0)
    assert pr.manual_init[0][:2] == pytest.approx(seed.tolist())
    assert th["lo_A"] < BOTT_R7_1758[2] < th["hi_A"] < 600                # 17 % rms; [0.6, 1.6] x the estimate
    assert pr.t_range == pytest.approx((th["lo_A"], th["hi_A"]))
    assert pr.cfg["simulation"]["thickness"]["max_A"] == pytest.approx(th["hi_A"])
    assert cfg["simulation"]["thickness"]["max_A"] == 1500               # the caller's config is not changed
    sim = pr.fm.sim
    dx = max(sim.cell_lengths[i] / sim.px_per_cell(i) for i in range(2))
    w = ig.window_px(sim.t_max, dx, 30.0)
    assert sim.window_px() == (None if w >= min(sim.gpts()) else w)


SMALL = ["experiment.preprocess.crop=[64,64]", "simulation.thickness.max_A=120", "specimen.extent_A=[30,30]",
         "postprocess.intensity.mode=sum", "bo.params.thickness_A=[10,120]", "calibration.inplane_rotation_deg=30",
         "bo.params.inplane_rotation_deg=null", "bo.reduction.num_tiles=2", "simulation.engine=cupy",
         "bo.params.tilt_y_mrad=[-20,20]", "bo.params.tilt_x_mrad=[-20,20]"]
TRUTH = (60.0, 1.0, -2.0)


@pytest.fixture(scope="module")
def synthetic():
    from bott.pipeline import Problem
    pr = Problem(load_config(REPO / "configs/si_1758.yaml", SMALL))
    truth = pr.fm.pattern(TRUTH[0], TRUTH[1], TRUTH[2], 30.0)
    return dataclasses.replace(pr.exp, pattern=truth, full_pattern=None), pr.fm


def test_bfdf_screen_seeds_at_the_best_candidate(synthetic, monkeypatch):
    from bott.pipeline import Problem
    exp, fm = synthetic
    # BF and DF disagree; df_twofold is 1.4 mrad from the truth, the others far
    monkeypatch.setattr(Problem, "_tilt_estimates", lambda self: {
        "bf_dip": (9.0, 8.0), "df_twofold": (2.0, -3.0), "twofold": (-12.0, 4.0)})
    cfg = load_config(REPO / "configs/si_1758.yaml", SMALL + [
        "bo.tilt_init=bfdf", "bo.tilt_init_halfwidth_mrad=3", "bo.tilt_init_screen.n=3", "bo.tilt_init_screen.half_mrad=1"])
    pr = Problem(cfg, exp=exp, forward=fm)
    ti = pr.tilt_init
    assert ti["mode"] == "screen" and ti["used"]
    assert ti["screen"]["best"]["name"] == "df_twofold"
    assert ti["screen"]["n_evaluations"] == 27
    best = np.array(ti["screen"]["best"]["tilt"])
    assert np.hypot(*(best - TRUTH[1:])) < 0.75                        # the 1 mrad grid around (2, -3)
    lo, hi = pr.bounds[pr.names.index("tilt_y_mrad")]
    assert (lo, hi) == pytest.approx((best[0] - 3, best[0] + 3))


def test_bfdf_screen_falls_back_when_no_candidate_is_trusted(synthetic, monkeypatch):
    from bott.pipeline import Problem
    exp, fm = synthetic
    monkeypatch.setattr(Problem, "_tilt_estimates", lambda self: {"bf_dip": (12.0, 8.0), "df_twofold": (-12.0, 4.0)})
    cfg = load_config(REPO / "configs/si_1758.yaml", SMALL + [
        "bo.tilt_init=bfdf", "bo.tilt_init_screen.n=2", "bo.tilt_init_screen.max_loss=1e-9",
        "bo.tilt_init_fallback_mrad=15"])
    pr = Problem(cfg, exp=exp, forward=fm)
    assert pr.tilt_init["mode"] == "wide" and not pr.tilt_init["used"]
    assert pr.bounds[pr.names.index("tilt_y_mrad")] == (-15.0, 15.0)
    assert pr.manual_init[0][:2] == pytest.approx(pr.tilt_init["screen"]["best"]["tilt"])   # still the first point


def test_exact_polish_stack_matches_the_full_canvas(synthetic):
    from bott.pipeline import Problem
    exp, _ = synthetic
    win = Problem(load_config(REPO / "configs/si_1758.yaml", SMALL + ["simulation.window_px=64"]), exp=exp)
    full = Problem(load_config(REPO / "configs/si_1758.yaml", SMALL), exp=exp)
    assert win.fm.sim.window_px() == 64 and full.fm.sim.window_px() is None
    t1, l1 = win.loss_stack(1.0, -2.0, t_stop=120, exact=True)
    t2, l2 = full.loss_stack(1.0, -2.0, t_stop=120)
    assert np.allclose(t1, t2) and np.allclose(l1, l2, rtol=1e-5, atol=1e-9)
    _, lw = win.loss_stack(1.0, -2.0, t_stop=120)
    assert not np.allclose(lw, l2, rtol=1e-5)                           # the window is approximate
