"""Round-10 PtyRAD params: uniform 50 x 10 A object, full fast-acbf probe with C10 at the mid-plane, BOTT tilt."""
import importlib.util
import json

import pytest
import yaml

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("mp10", REPO / "scripts/survey/make_ptyrad_r10.py")
mp10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp10)

AB = {"C10": 210.9, "C12a": 6.6, "C12b": -13.78, "C21a": -1139.69, "C21b": 415.4, "C23a": 623.6, "C23b": 627.08}


def params(fit=None):
    base = yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8"))
    run = {"label": "s1758", "pattern": "/data/1758.hdf5", "tilt": [2.3149, 4.9211],
           "fit": fit or {"aberrations_mid": AB, "simu_npix_needed": 192, "meta": {"step": 0.5002768623205391},
                                               "wavelength": 0.0196875, "dx_ptyrad": 0.150444}}
    return mp10.make_params(base, run, "/out")


def test_object_is_uniform_50_nm_in_1_nm_slices():
    ip = params()["init_params"]
    assert ip["obj_Nlayer"] == 50 and ip["obj_slice_thickness"] == 10.0


def test_probe_takes_every_fitted_aberration_with_the_midplane_c10_moved_to_the_entrance():
    ab = params()["init_params"]["probe_aberrations"]
    assert ab == {**AB, "C10": pytest.approx(210.9 - 250.0)}     # nothing is left over from the template


def test_higher_order_template_terms_do_not_survive():
    base = yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8"))
    base["init_params"]["probe_aberrations"]["Cs"] = 5000
    run = {"label": "s", "pattern": "p", "tilt": [0, 0],
           "fit": {"aberrations_mid": AB, "meta": {"step": 0.5}, "wavelength": 0.0196875, "dx_ptyrad": 0.150444}}
    p = mp10.make_params(base, run, "/out")
    assert "Cs" not in p["init_params"]["probe_aberrations"]


def test_recon_settings():
    p = params()
    rp, up = p["recon_params"], p["model_params"]["update_params"]
    assert rp["NITER"] == 200
    b = rp["BATCH_SIZE"]
    assert b["size"] * b["grad_accumulation"] == 16
    assert rp["INDICES_MODE"] == {"mode": "center", "subscan_slow": 64, "subscan_fast": 64}
    assert up["obja"]["lr"] == up["objp"]["lr"] == 1e-3
    assert up["probe"]["lr"] == 1e-4 and up["probe_pos_shifts"]["lr"] == 5e-4        # unchanged
    assert rp["output_dir"] == "/out/s1758"


def test_tilt_is_fixed_at_bott():
    p = params()
    assert p["init_params"]["tilt_params"] == {"tilt_type": "all", "init_tilts": [[2.315, 4.921]]}
    assert p["model_params"]["update_params"]["obj_tilts"]["lr"] == 0


def test_runs_cover_the_thin_datasets_with_the_polished_bott_values(tmp_path):
    rows = [{"name": "s1758", "bott": {"tilt_y_mrad": 2.3, "tilt_x_mrad": 4.9, "thickness_A": 220.0,
                                       "thickness_polished_A": 219.0}},
            {"name": "s1857", "bott": {"tilt_y_mrad": 1.4, "tilt_x_mrad": 2.2, "thickness_A": 1340.0}}]
    stem = "1758_x"
    (tmp_path / stem / "acbf").mkdir(parents=True)
    (tmp_path / stem / "acbf" / "fit.json").write_text(json.dumps(
        {"aberrations_mid": AB, "simu_npix_needed": 192, "meta": {"step": 0.5}}))
    runs = mp10.make_runs(rows, tmp_path, "/data", names=["1758"])
    assert [r["label"] for r in runs] == ["s1758"]
    assert runs[0]["pattern"] == "/data/1758_x.hdf5" and runs[0]["tilt"] == [2.3, 4.9]
    assert runs[0]["thickness_A"] == 219.0
    with pytest.raises(FileNotFoundError):
        mp10.make_runs(rows, tmp_path, "/data", names=["1857"])


def test_window_holds_the_probe_at_the_bottom_slice_with_its_walk():
    base = yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8"))
    fit = {"aberrations_mid": AB, "simu_npix_needed": 192, "meta": {"step": 0.5}, "wavelength": 0.0196875,
           "dx_ptyrad": 0.150444}
    w = {}
    for name, tilt in (("flat", [0.0, 0.0]), ("tilted", [-33.6, -1.7])):
        p = mp10.make_params(base, {"label": "s", "pattern": "p", "tilt": tilt, "fit": fit}, "/out")
        assert p["init_params"]["simu_match_mode"] == "resample"
        w[name] = p["init_params"]["simu_Npix"]
    assert w["flat"] == 256                                      # ~26 A at 70 %: 38 A
    assert w["tilted"] >= 512                                    # 16 A of walk: the probe needs ~55 A of window


def test_large_windows_split_the_batch_but_keep_16_positions_per_update():
    assert mp10.batch(320) == {"size": 16, "grad_accumulation": 1}
    assert mp10.batch(448) == {"size": 8, "grad_accumulation": 2}
    assert mp10.batch(576) == {"size": 4, "grad_accumulation": 4}
