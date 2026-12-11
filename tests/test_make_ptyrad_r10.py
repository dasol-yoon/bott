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
    assert rp["BATCH_SIZE"] == {"size": 16, "grad_accumulation": 1}
    assert p["init_params"]["simu_Npix"] == 384 and p["init_params"]["simu_match_mode"] == "resample"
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


def test_rerun_window_splits_the_batch_to_fit_the_gpu():
    base = yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8"))
    for npix, g in ((384, 1), (512, 2), (576, 4)):
        run = {"label": "s1818", "pattern": "p", "tilt": [0, 0], "npix": npix,
               "fit": {"aberrations_mid": AB, "meta": {"step": 0.5}}}
        p = mp10.make_params(base, run, "/out")
        assert p["init_params"]["simu_Npix"] == npix
        assert p["recon_params"]["BATCH_SIZE"] == {"size": 16 // g, "grad_accumulation": g}      # 16 in effect


def test_rerun_covers_only_the_datasets_over_the_window_rule():
    assert set(mp10.RERUN) < set(mp10.THIN) and min(mp10.RERUN.values()) > mp10.NPIX


def refined(**kw):
    base = yaml.safe_load((REPO / "scripts/calibrate/ptyrad_si1758_template.yaml").read_text(encoding="utf-8"))
    run = {"label": "s1816", "pattern": "p", "tilt": [-25.0, 0.5], "npix": 512,
           "fit": {"aberrations_mid": AB, "meta": {"step": 0.5}}}
    return mp10.make_refine(mp10.make_params(base, run, "/out"), "/ck/model.hdf5", **kw)


def test_refinement_continues_from_the_checkpoint_for_50_iterations():
    p = refined()
    ip = p["init_params"]
    for k in ("obj", "probe", "pos"):
        assert ip[f"{k}_source"] == "PtyRAD" and ip[f"{k}_params"] == "/ck/model.hdf5"
    assert ip["pos_scan_rand_std"] is None                        # else the loaded positions are jittered again
    assert p["recon_params"]["NITER"] == 50
    assert p["constraint_params"]["obj_z_recenter"]["start_iter"] is None
    assert ip["obj_z_resample"] is None and ip["simu_Npix"] == 512
    assert p["constraint_params"]["obj_zblur"]["std"] == 1


def test_finer_slices_keep_the_depth_smoothing_and_the_effective_batch():
    p = refined(dz_A=5.0)
    ip, cp = p["init_params"], p["constraint_params"]
    assert ip["obj_z_resample"] == {"mode": "target_slice_thickness", "value": 5.0}
    assert ip["obj_Nlayer"] == 50 and ip["obj_slice_thickness"] == 10.0      # what the checkpoint holds
    assert cp["obj_zblur"]["std"] == 2 and cp["obj_zblur"]["kernel_size"] == 9
    assert cp["kz_filter"]["beta"] == 2
    assert p["loss_params"]["loss_sparse"]["weight"] == pytest.approx(0.2)
    b = p["recon_params"]["BATCH_SIZE"]
    assert b["size"] * b["grad_accumulation"] == 16 and b["size"] * 100 * 512 ** 2 <= 1.2e8


def test_padded_checkpoint_keeps_its_slice_thickness():
    ip = refined(pad_top=10)["init_params"]
    assert ip["obj_Nlayer"] == 60 and ip["obj_slice_thickness"] == 10.0 and ip["obj_z_resample"] is None


def test_refinement_halves_the_learning_rates_and_keeps_the_projected_object_step_for_finer_slices():
    lr = {k: v["lr"] for k, v in refined()["model_params"]["update_params"].items()}
    assert lr["obja"] == lr["objp"] == pytest.approx(5e-4)
    assert lr["probe"] == pytest.approx(5e-5) and lr["probe_pos_shifts"] == pytest.approx(2.5e-4)
    lr5 = {k: v["lr"] for k, v in refined(dz_A=5.0)["model_params"]["update_params"].items()}
    assert lr5["objp"] == lr5["obja"] == pytest.approx(2.5e-4) and lr5["probe"] == lr["probe"]
