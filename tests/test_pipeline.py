"""End to end on a self-generated target: the truth has zero loss, profile mode recovers the thickness, CLI runs."""
import dataclasses

import numpy as np
import pytest

from bott.config import load_config
from tests.conftest import REPO, gpu_available

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
TRUTH = dict(thickness_A=60.0, tilt_y_mrad=1.0, tilt_x_mrad=-2.0, inplane_rotation_deg=30.0)


OVR = ["experiment.preprocess.crop=[64,64]", "simulation.thickness.max_A=120", "specimen.extent_A=[30,30]",
        "postprocess.intensity.mode=sum", "bo.params.thickness_A=[10,120]", "calibration.inplane_rotation_deg=30",
        "bo.params.inplane_rotation_deg=[0,60]", "bo.reduction.num_tiles=2", "bo.thickness_mode=direct"]


@pytest.fixture(scope="module")
def problem():
    from bott.pipeline import Problem
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR)    # crop 64 reaches 32 mrad: beyond the 30 mrad BF disk
    pr = Problem(cfg)
    truth = pr.fm.pattern(TRUTH["thickness_A"], TRUTH["tilt_y_mrad"], TRUTH["tilt_x_mrad"], TRUTH["inplane_rotation_deg"])
    exp = dataclasses.replace(pr.exp, pattern=truth, full_pattern=None)   # the tilt init then reads the crop
    return Problem(cfg, exp=exp, forward=pr.fm)


def test_truth_has_zero_loss(problem):
    assert problem.loss_at(60.0, 1.0, -2.0, 30.0) < 1e-12
    l = [problem.loss_at(60.0, 1.0 + d, -2.0, 30.0) for d in (0.25, 0.5, 1.0)]
    assert 0 < l[0] < l[1] < l[2]


def test_param_names_and_theta(problem):
    assert problem.names == ["thickness_A", "tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg"]
    assert problem.theta_period == 180.0


def test_profile_mode_recovers_thickness(problem):
    from bott.pipeline import Problem
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + ["bo.thickness_mode=profile"])
    pp = Problem(cfg, exp=problem.exp, forward=problem.fm)
    assert pp.names == ["tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg"]
    img, info = pp.evaluate([1.0, -2.0, 30.0])
    assert abs(info["thickness_A"] - 60.0) < 1.0                      # nearest exit plane (dz = 1.92 A)
    t, loss = pp.loss_stack(1.0, -2.0, 30.0, t_stop=120)
    assert abs(t[np.argmin(loss)] - 60.0) < 1.0


def test_cli_check(capsys):
    from bott.cli import main
    assert main(["check", "--config", str(REPO / "configs/si_1758.yaml"), "--set", "simulation.thickness.max_A=100",
                 "--set", "bo.params.thickness_A=[10,100]"]) == 0
    out = capsys.readouterr().out
    assert "0.9974 mrad/px" in out and "theta period 180.0 deg" in out


def test_run_writes_checkpoint_profile_curve_and_resumes(problem, tmp_path):
    from bott.config import deep_merge
    from bott.pipeline import run
    cfg = deep_merge(problem.cfg, {"output": {"dir": str(tmp_path), "save_patterns": True},
                                   "bo": {"algo": "EI", "n_init": 3, "max_iter": 4,
                                          "params": {"inplane_rotation_deg": None}}})
    from bott.pipeline import Problem
    pr = Problem(cfg, exp=problem.exp, forward=problem.fm)
    res, best, out = run(cfg, problem=pr)
    assert res.X.shape[0] == 4 and (out / "trial_0.pt").exists() and (out / "trial_0.config.yaml").exists()
    curve = np.load(out / "trial_0_thickness_curve.npz")
    assert curve["thickness_A"][np.argmin(curve["loss"])] == pytest.approx(best["thickness_polished_A"])
    res2, _, _ = run(deep_merge(cfg, {"bo": {"max_iter": 5}}), problem=pr)       # resumes: 4 -> 5
    np.testing.assert_allclose(res2.X[:4].numpy(), res.X.numpy())
    assert res2.X.shape[0] == 5


def test_tilt_init_narrows_bounds_and_seeds_bo(problem, monkeypatch):
    """bo.tilt_init: a +-halfwidth window (inside bo.params) centred on the estimate, which goes first. auto reads the
    2-fold centre; on this thin (60 A) static target it is pulled toward the disk centre (about -0.1, -0.1) but the
    window still holds the truth (1, -2). When the significance gate fails, auto applies the fallback bounds."""
    from bott import laue
    from bott.pipeline import Problem
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + ["bo.tilt_init=laue", "bo.tilt_init_halfwidth_mrad=3"])
    pr = Problem(cfg, exp=problem.exp, forward=problem.fm)
    ti = pr.tilt_init
    assert ti["used"]
    for k, est in (("tilt_y_mrad", ti["tilt_y_mrad"]), ("tilt_x_mrad", ti["tilt_x_mrad"])):
        lo, hi = pr.bounds[pr.names.index(k)]
        assert hi - lo == pytest.approx(6.0) and -10 <= lo and hi <= 10
        assert lo - 1e-9 <= pr.manual_init[0][pr.names.index(k)] <= hi + 1e-9
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + ["bo.tilt_init=auto"])
    pa = Problem(cfg, exp=problem.exp, forward=problem.fm)
    assert pa.tilt_init["method"] == "symmetry" and pa.tilt_init["used"]
    for k in ("tilt_y_mrad", "tilt_x_mrad"):
        lo, hi = pa.bounds[pa.names.index(k)]
        assert lo < TRUTH[k] < hi and hi - lo == pytest.approx(8.0)
        assert pa.manual_init[0][pa.names.index(k)] == pytest.approx(pa.tilt_init[k])
    monkeypatch.setattr(laue, "Z_MIN", 1e9)                     # force "no centre found"
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + ["bo.tilt_init=auto"])
    pn = Problem(cfg, exp=problem.exp, forward=problem.fm)
    assert not pn.tilt_init["used"] and pn.bounds == problem.bounds and pn.manual_init == []
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + ["bo.tilt_init=auto", "bo.tilt_init_fallback_mrad=3"])
    pf = Problem(cfg, exp=problem.exp, forward=problem.fm)
    assert not pf.tilt_init["used"]
    for k in ("tilt_y_mrad", "tilt_x_mrad"):
        assert pf.bounds[pf.names.index(k)] == (-3.0, 3.0)
