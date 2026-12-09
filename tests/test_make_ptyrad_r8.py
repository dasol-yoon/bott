"""Round-8 PtyRAD initialisation: depth rule, C10 plane conversion, probe window, params overrides."""
import importlib.util
import json

import yaml

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("mp8", REPO / "scripts/survey/make_ptyrad_r8.py")
mp8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp8)


def test_depth_rule_and_c10_entrance_plane():
    assert mp8.n_layers(223.0, 10.0) == 32                       # 1.2 * 223 + 50 = 317.6 A -> 32 slices of 10 A
    assert mp8.n_layers(998.0, 20.0) == 63                       # 1247.6 A -> 63 slices of 20 A
    assert mp8.c10_entrance(210.9, 32, 10.0) == 210.9 - 160.0    # mid-plane C10 minus half the object box


def test_params_carry_depth_c10_window_tilt_and_subscan(tmp_path):
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"aberrations_mid": {"C10": 210.9, "C12a": 6.6}, "simu_npix_needed": 192}))
    run = {"label": "s1758_r8", "pattern": "/data/1758.hdf5", "tilt": [2.11, 4.80], "thickness_A": 223.0,
           "fit": str(fit)}
    p = mp8.make_params(yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8")), run,
                        out_dir=tmp_path, niter=100, subscan=64, scan_step=0.5003)
    ip = p["init_params"]
    assert ip["obj_Nlayer"] == 32 and ip["obj_slice_thickness"] == 10.0
    assert ip["probe_aberrations"]["C10"] == round(210.9 - 160.0, 2)
    assert ip["probe_aberrations"]["C12a"] == 14                  # only C10 is taken from the fit
    assert ip["simu_Npix"] == 192 and ip["simu_match_mode"] == "resample"
    assert ip["tilt_params"]["init_tilts"] == [[2.11, 4.8]]
    assert ip["meas_params"]["path"] == "/data/1758.hdf5" and ip["pos_scan_step_size"] == 0.5003
    assert p["recon_params"]["INDICES_MODE"] == {"mode": "center", "subscan_slow": 64, "subscan_fast": 64}
    assert p["recon_params"]["NITER"] == 100
    # ablations: keep the template C10, the 128 px window, start z-recentring at iteration 1
    q = mp8.make_params(yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8")),
                        {**run, "c10": "template", "simu_npix": None, "z_recenter_start": 1},
                        out_dir=tmp_path, niter=100, subscan=64, scan_step=0.5003)
    assert q["init_params"]["probe_aberrations"]["C10"] == 40 and q["init_params"]["simu_Npix"] is None
    assert q["constraint_params"]["obj_z_recenter"]["start_iter"] == 1
