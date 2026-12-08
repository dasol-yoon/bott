"""BO loop: identical proposals to the pre-refactor loop on the golden analytic problem; resume works."""
import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from bott.bo import Objective, run_bo, solve_eps_delta
from tests.golden import make_golden as mg

G = np.load(mg.OUT / "bo_fake.npz")


def evaluate(x):
    return gaussian_filter(mg.fake_physics(*x), 1.0), {}


def objective():
    gt = gaussian_filter(mg.fake_physics(*G["truth"]), 1.0)
    return Objective(gt, {"type": "square", "num_tiles": 2}, {"type": "SSE", "dp_pow": 1}, tile_scale=12.0)


@pytest.mark.parametrize("algo", ["EI", "EICF"])
def test_same_proposals_as_legacy_loop(algo):
    r = run_bo(evaluate, ["thickness_A", "tilt_x", "tilt_y"], [(10, 500), (-10, 10), (-10, 10)], objective(),
               algo=algo, trial=0, n_init=4, max_iter=7, eicf={"eps_base": 10, "eps_c": 1.5})
    np.testing.assert_allclose(r.X.numpy(), G[f"{algo}_X"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(r.pixel_loss.numpy(), G[f"{algo}_loss"], rtol=1e-9)


def test_resume_continues_identically(tmp_path):
    names, bounds = ["t", "a", "b"], [(10, 500), (-10, 10), (-10, 10)]
    full = run_bo(evaluate, names, bounds, objective(), algo="EICF", n_init=4, max_iter=7)
    ck = tmp_path / "trial_0.pt"
    run_bo(evaluate, names, bounds, objective(), algo="EICF", n_init=4, max_iter=5, checkpoint=ck)
    res = run_bo(evaluate, names, bounds, objective(), algo="EICF", n_init=4, max_iter=7, checkpoint=ck)
    np.testing.assert_allclose(res.X.numpy(), full.X.numpy(), atol=1e-6)


def test_tile_scale_auto_uses_actual_tile_sizes():
    o = Objective(np.ones((80, 80)), {"type": "square", "num_tiles": 3}, {"type": "SSE"}, tile_scale="auto")
    np.testing.assert_allclose(o.tile_scale.numpy() ** 2, [676, 676, 728, 676, 676, 728, 728, 728, 784])


def test_solve_eps_delta_matches_legacy():
    from bott.legacy.optimization import solve
    p = torch.tensor([[10.0], [1.0], [5.0], [0.2]], dtype=torch.float64)
    q = torch.tensor([[1.0], [1.0], [0.0], [3.0]], dtype=torch.float64)
    for a, b in zip(solve_eps_delta(p, q, 10, 0.5), solve(p, q, 10, 0.5)):
        assert torch.allclose(a, b)
