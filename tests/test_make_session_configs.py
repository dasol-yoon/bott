"""Session config generator: datasets scanned coarser than --max-step-A are left out of the survey."""
import importlib.util
import sys

import yaml

from tests.conftest import REPO


def test_coarse_scan_datasets_are_skipped_and_tilt_opens_to_50_mrad(tmp_path, monkeypatch):
    names = ["1750_300kv_30mrad_300mm_14.5Mx_df10_vacuum.hdf5", "1837_300kv_30mrad_300mm_14.5Mx_df10.hdf5",
             "1841_300kv_30mrad_300mm_14.5Mx_df10_step4A.hdf5", "1918_300kv_30mrad_300mm_14000x_df10_LM.hdf5"]
    (tmp_path / "names.txt").write_text("\n".join(names))
    spec = importlib.util.spec_from_file_location("msc", REPO / "scripts/survey/make_session_configs.py")
    msc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msc)
    monkeypatch.setattr(sys, "argv", ["x", "--data-dir", "/d", "--base", "b.yaml", "--out-dir", str(tmp_path / "o"),
                                      "--results", "/r", "--list-from", str(tmp_path / "names.txt")])
    msc.main()
    assert sorted(p.name for p in (tmp_path / "o").glob("*.yaml")) == ["1837.yaml"]
    bo = yaml.safe_load((tmp_path / "o" / "1837.yaml").read_text())["bo"]
    assert bo["params"]["tilt_y_mrad"] == [-50.0, 50.0] and bo["tilt_init_fallback_mrad"] == 50.0


def test_round9_init_options_written(tmp_path, monkeypatch):
    names = ["1750_300kv_30mrad_300mm_14.5Mx_df10_vacuum.hdf5", "1857_300kv_30mrad_300mm_14.5Mx_df10.hdf5"]
    (tmp_path / "names.txt").write_text("\n".join(names))
    spec = importlib.util.spec_from_file_location("msc", REPO / "scripts/survey/make_session_configs.py")
    msc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msc)
    monkeypatch.setattr(sys, "argv", ["x", "--data-dir", "/d", "--base", "b.yaml", "--out-dir", str(tmp_path / "o"),
                                      "--results", "/r", "--list-from", str(tmp_path / "names.txt"),
                                      "--tilt-init", "bfdf", "--screen-max-loss", "2.0", "--thickness-init", "ibf",
                                      "--ibf-offset", "0.019", "--window", "auto", "--thickness", "20", "1500",
                                      "--calib-theta", "93.9", "--theta", "89", "99"])
    msc.main()
    cfg = yaml.safe_load((tmp_path / "o" / "1857.yaml").read_text())
    bo, sm = cfg["bo"], cfg["simulation"]
    assert bo["tilt_init"] == "bfdf" and bo["tilt_init_screen"]["max_loss"] == 2.0
    assert bo["tilt_init_agree_mrad"] == 3.0 and bo["tilt_init_halfwidth_mrad"] == 6.0
    assert bo["thickness_init"] == "ibf" and bo["thickness_init_ibf"]["offset"] == 0.019
    assert bo["thickness_init_ibf"]["path"] == str(REPO / "data/si/ibf_curves_si110_300kV_30mrad.npz")
    assert sm["window_px"] == "auto" and sm["thickness"]["max_A"] == 1500.0
    assert cfg["calibration"]["inplane_rotation_deg"] == 93.9 and bo["params"]["inplane_rotation_deg"] == [89.0, 99.0]
