"""Tilt-init records parsed from the work-pool task logs."""
import importlib.util

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("rc", REPO / "scripts/analysis/session_rerun_check.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def test_tilt_init_parsed_per_pass_and_dataset(tmp_path):
    used = ("run --config configs/altas/session_20260909/1857.yaml\nname s1857\n"
            "tilt init (symmetry): (+1.23, +1.28) mrad, z = 21.8, edge 75, prominence 4.40: centre found, used; "
            "tilt bounds [[-4.77, 7.23], [-4.72, 7.28], [84.0, 104.0]]\n")
    rejected = ("name s1744\ntilt init (symmetry): (-18.25, -34.84) mrad, z = 4.7, edge 0, prominence 1.15: "
                "no centre, not used; tilt bounds [[-17.0, 17.0], [-17.0, 17.0], [84.0, 104.0]]\n")
    for i, t in enumerate((used, rejected)):
        (tmp_path / "base" / str(i)).mkdir(parents=True)
        (tmp_path / "base" / str(i) / "task.log").write_text(t)
    (tmp_path / "wide" / "0").mkdir(parents=True)
    (tmp_path / "wide" / "0" / "task.log").write_text("name s1816\nno init line\nBO params ['tilt_y_mrad', 'tilt_x_mrad', 'inplane_rotation_deg'] "
                                                 "bounds [(-40.0, 0.0), (-15.0, 15.0), (84.0, 104.0)]; theta0 93.2 deg\n")
    r = rc.tilt_inits([f"p_base={tmp_path / 'base'}", f"p_wide={tmp_path / 'wide'}"])
    assert r[("p_base", "s1857")]["used"] and r[("p_base", "s1857")]["estimate_mrad"] == [1.23, 1.28]
    assert r[("p_base", "s1857")]["bounds"] == [[-4.77, 7.23], [-4.72, 7.28]]
    assert not r[("p_base", "s1744")]["used"] and r[("p_base", "s1744")]["source"] == "symmetry rejected, fallback"
    assert r[("p_wide", "s1816")]["source"].startswith("none")
    assert r[("p_wide", "s1816")]["source"] == "none (hand-set bounds)"
    assert r[("p_wide", "s1816")]["bounds"] == [[-40.0, 0.0], [-15.0, 15.0]]
