"""PtyRAD follow-up generator: object depth sized to the BOTT thickness."""
import importlib.util
from pathlib import Path

import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("session_followup", REPO / "scripts/survey/session_followup.py")
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


@pytest.mark.parametrize("t, n", [(107.5, 30), (222.7, 30), (357.1, 43), (599.1, 72), (900.0, 72)])
def test_n_layers_covers_the_bott_thickness_with_margin(t, n):
    assert sf.n_layers(t, slice_A=10.0, margin=1.2, lo=30, hi=72) == n


def test_merge_keeps_the_lowest_loss_pass_per_set_and_records_it():
    rows = [{"name": "s1816", "loss": 3.1, "at_bound": ["tilt_y_mrad"], "pass": "base"},
            {"name": "s1816", "loss": 0.79, "at_bound": [], "pass": "wide"},
            {"name": "s1758", "loss": 0.60, "at_bound": [], "pass": "base"}]
    m = {r["name"]: r for r in sf.merge_rows(rows)}
    assert m["s1816"]["pass"] == "wide" and m["s1816"]["loss"] == 0.79
    assert m["s1816"]["other_passes"] == [{"pass": "base", "loss": 3.1, "at_bound": ["tilt_y_mrad"]}]
    assert m["s1758"]["pass"] == "base" and m["s1758"]["other_passes"] == []
    assert [r["name"] for r in sf.merge_rows(rows)] == ["s1758", "s1816"]


def test_collect_passes_skips_runs_still_in_progress(monkeypatch, tmp_path):
    done = {"name": "s1901", "loss": 1.48, "at_bound": [], "finished": True}
    running = {"name": "s1905", "loss": 1.30, "at_bound": [], "finished": False}
    monkeypatch.setattr(sf, "collect", lambda d, trial=1: [dict(done), dict(running)])
    rows = sf.collect_passes([str(tmp_path / "thick")], 0)
    assert [r["name"] for r in rows] == ["s1901"] and rows[0]["pass"] == "thick"


def _fake_4d(path, step_A):
    import h5py
    with h5py.File(path, "w") as f:
        c = f.create_group("datacube_root/metadatabundle/calibration")
        c["R_pixel_size"] = step_A
        c["R_pixel_units"] = b"A"


def test_scan_step_is_read_from_the_file(tmp_path):
    _fake_4d(tmp_path / "a.hdf5", 4.002214898564318)
    assert sf.scan_step_A(tmp_path / "a.hdf5") == pytest.approx(4.0022149)


def test_ptyrad_generator_uses_the_file_step_and_skips_sets_too_coarse_for_ptychography(monkeypatch, tmp_path):
    """1841/1842/1844 were scanned at 4 A over 607 A; the template's 0.5 A made PtyRAD fit a wrong geometry."""
    import argparse

    import yaml
    for name, step in (("s1837", 0.5002768), ("s1841", 4.0022149), ("s1900", 0.7)):
        _fake_4d(tmp_path / f"{name}.hdf5", step)
    rows = [{"name": n, "pattern": str(tmp_path / f"{n}.hdf5"), "tilt_y_mrad": 1.0, "tilt_x_mrad": 2.0,
             "thickness_A": 300.0} for n in ("s1837", "s1841", "s1900")]
    monkeypatch.setattr(sf, "collect", lambda results, trial: rows)
    tpl = {"init_params": {"meas_params": {"path": ""}, "pos_scan_step_size": 0.5002, "obj_slice_thickness": 10,
                           "obj_Nlayer": 30},
           "hypertune_params": {"if_hypertune": True}, "recon_params": {}}
    (tmp_path / "tpl.yaml").write_text(yaml.safe_dump(tpl))
    a = argparse.Namespace(template=str(tmp_path / "tpl.yaml"), out_dir=str(tmp_path / "out"), results="r", trial=0,
                           only=None, layers_auto=False, layers_min=30, layers_max=72, niter=5, max_step_A=1.0)
    sf.cmd_ptyrad(a)
    jobs = (tmp_path / "out" / "joblist.txt").read_text().split()
    assert [Path(j).stem for j in jobs] == ["params_s1837", "params_s1900"]
    p = yaml.safe_load((tmp_path / "out" / "params_s1900.yaml").read_text())
    assert p["init_params"]["pos_scan_step_size"] == pytest.approx(0.7)
    assert not (tmp_path / "out" / "params_s1841.yaml").exists()
