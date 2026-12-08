"""Stage 0: the pre-refactor code still reproduces its golden outputs (removed once the old modules are retired)."""
import os, tempfile
import numpy as np
import pytest
import torch
from tests.conftest import gpu_available
from tests.golden import make_golden as mg

GOLD = mg.OUT


def test_old_bo_loop_reproduces_golden_proposals():
    from bott.legacy.problem import OptimizationProblem
    from bott.legacy.optimization import run_one_trial
    from scipy.ndimage import gaussian_filter
    g = np.load(GOLD / "bo_fake.npz")
    gt = torch.tensor(gaussian_filter(mg.fake_physics(*g["truth"]), 1.0))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            prob = OptimizationProblem(ground_truth=gt, output_path=td, save_results=False,
                                       reduction_params={"reduction_type": "square", "reduction_kwargs": {"num_tiles": 2}},
                                       loss_params={"loss_type": "SSE", "dp_pow": 1}, bounds=[(10, 500), (-10, 10), (-10, 10)],
                                       noise_std=0, dtype=torch.float64, device="cpu", params_abtem={},
                                       scale_factor=torch.tensor([12.0] * 4), overall_scaling_factor=1)
            prob.physics_model = mg.fake_physics
            run_one_trial("fake", prob, "EICF", trial=0, n_init_evals=4, max_iter=7, dtype=torch.float64,
                          device_botorch="cpu", eps_base=10, eps_c=1.5)
            r = torch.load("results/fake/EICF/trial_0.pt", weights_only=False)
        finally:
            os.chdir(cwd)
    np.testing.assert_allclose(r["train_X"].numpy(), g["EICF_X"], rtol=0, atol=1e-6)


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
def test_old_simulate_cbed_reproduces_golden():
    from bott.legacy.physics_models import simulate_cbed
    g = np.load(GOLD / "sim_code_A.npz")
    t, tx, ty = g["points"][1]
    out = simulate_cbed(t, tx, ty, dict(mg.CODE_A), device_simu="gpu", scan_coords=mg.SCAN)
    np.testing.assert_allclose(out, g["raw"][1], rtol=1e-4, atol=1e-9)
