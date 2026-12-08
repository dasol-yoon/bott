"""Generate the Stage 0 golden files from the PRE-REFACTOR code (commit a270b95 API).

Run once from the repo root:  python tests/golden/make_golden.py
Outputs (small .npz, committed):
  sim_code_A.npz   old simulate_cbed (abTEM (kx, ky) layout, beam tilt) at 3 (t, tx, ty), raw and resampled to 80x80
  bo_fake.npz      first BO proposals of the old run_one_trial (EI, EICF) on a cheap analytic forward model
"""
import os, sys, tempfile
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent

CODE_A = {
    "path_crystal": str(REPO / "data/si/legacy/one_layer_Si_110_77A.cif"),
    "potential_extent_x": 77.3, "potential_extent_y": 77.3, "lateral_sampling": 0.115, "vertical_sampling": 3.8,
    "potential_parametrization": "lobato", "potential_projection": "finite", "vac_x": 0,
    "random_seed": 42, "use_frozen_phonon": False, "num_phonon_configs": 20, "phonon_sigma": {"Si": 0.1},
    "energy": 300e3, "convergence_angle": 30.0, "df": 0, "aberrations": {}, "detector_angle": 40.1,
    "scan_step_size": 0.3, "return_pacbed": True,
}
POINTS = [(100.0, 0.0, 0.0), (200.0, 3.0, -2.0), (350.0, -5.0, 4.0)]
SCAN = [[35, 35], [40, 40]]


def golden_sim():
    from bott.legacy.physics_models import simulate_cbed
    import abtem
    raw, res = [], []
    for t, tx, ty in POINTS:
        p = dict(CODE_A)
        raw.append(simulate_cbed(t, tx, ty, p, device_simu="gpu", scan_coords=SCAN))
        p.update(output_shape=(80, 80), output_angular_sampling=0.999)
        res.append(simulate_cbed(t, tx, ty, p, device_simu="gpu", scan_coords=SCAN))
    np.savez_compressed(OUT / "sim_code_A.npz", points=np.array(POINTS), raw=np.array(raw), resampled=np.array(res),
                        abtem_version=abtem.__version__, note="old convention: abTEM (kx, ky) arrays, probe tilt=(tx, ty)")


def golden_sim_commensurate():
    """Same as golden_sim but with slice thickness c/2 of the legacy CIF, so the crystal is a whole number of slices.

    The new Simulator only supports commensurate slicing, so this is the set the exact old->new mapping is tested on.
    """
    from bott.legacy.physics_models import simulate_cbed
    raw = []
    for t, tx, ty in POINTS:
        p = dict(CODE_A, vertical_sampling=7.73394931 / 2)
        raw.append(simulate_cbed(t, tx, ty, p, device_simu="gpu", scan_coords=SCAN))
    np.savez_compressed(OUT / "sim_code_A_commensurate.npz", points=np.array(POINTS), raw=np.array(raw),
                        slice_thickness=7.73394931 / 2, cell_c=7.73394931)


def fake_physics(thickness, tilt_x, tilt_y, device_simu=None, params_abtem=None, scan_coords=None):
    """Cheap smooth stand-in for a PACBED: a 24x24 Gaussian whose centre and width depend on (t, tx, ty)."""
    y, x = np.mgrid[:24, :24].astype(float)
    cy, cx, w = 11.5 + 0.4 * tilt_y, 11.5 + 0.4 * tilt_x, 3.0 + thickness / 100.0
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * w ** 2)) * (1 + 0.002 * thickness)


def golden_bo():
    from bott.legacy.problem import OptimizationProblem
    from bott.legacy.optimization import run_one_trial
    truth = (180.0, 2.0, -3.0)
    from scipy.ndimage import gaussian_filter
    gt = torch.tensor(gaussian_filter(fake_physics(*truth), 1.0))
    out = {}
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        for algo in ["EI", "EICF"]:
            prob = OptimizationProblem(ground_truth=gt, output_path=td, save_results=False,
                                       reduction_params={"reduction_type": "square", "reduction_kwargs": {"num_tiles": 2}},
                                       loss_params={"loss_type": "SSE", "dp_pow": 1}, bounds=[(10, 500), (-10, 10), (-10, 10)],
                                       noise_std=0, dtype=torch.float64, device="cpu", params_abtem={},
                                       scale_factor=torch.tensor([12.0] * 4), overall_scaling_factor=1)
            prob.physics_model = fake_physics
            run_one_trial("fake", prob, algo, trial=0, n_init_evals=4, max_iter=7, dtype=torch.float64,
                          device_botorch="cpu", eps_base=10, eps_c=1.5)
            r = torch.load(f"results/fake/{algo}/trial_0.pt", weights_only=False)
            out[f"{algo}_X"] = r["train_X"].numpy(); out[f"{algo}_loss"] = r["pixelLoss"].numpy()
        os.chdir(cwd)
    np.savez_compressed(OUT / "bo_fake.npz", truth=np.array(truth), **out)


if __name__ == "__main__":
    which = sys.argv[1:] or ["bo", "sim"]
    if "bo" in which: golden_bo()
    if "sim" in which: golden_sim()
    if "simc" in which: golden_sim_commensurate()
