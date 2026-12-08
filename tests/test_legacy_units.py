"""Stage 0: pin the behaviour of the pre-refactor helpers (CPU, fast)."""
import numpy as np
import pytest
import torch

from bott.legacy.physics_models import resample_to_angular_grid
from bott.legacy.utils import measure_bf_disk_radius
from bott.reduction import get_square_tiles
from bott.legacy.optimization import solve
from bott.loss import SSE


def disk(n, r, c=None, blur=0.0):
    from scipy.ndimage import gaussian_filter
    c = (n - 1) / 2 if c is None else c
    y, x = np.mgrid[:n, :n]
    d = (np.hypot(y - c, x - c) <= r).astype(float)
    return gaussian_filter(d, blur) if blur else d


def test_resample_conserves_intensity_inside_common_range():
    rng = np.random.default_rng(0)
    img = rng.random((128, 128))
    out = resample_to_angular_grid(img, 0.5, (40, 40), 1.0)        # covers 40 mrad of the 64 mrad input
    sub = img[64 - 40:64 + 40, 64 - 40:64 + 40]                    # same angular range on the input grid
    assert out.sum() == pytest.approx(sub.sum(), rel=2e-3)


def test_resample_matching_grids_is_identity_up_to_edge_smoothing():
    # Linear sub-sampling inside each output pixel acts as box x triangle smoothing (~0.35 px):
    # flat regions are exact, a hard 0/1 edge changes by at most ~0.31.
    img = disk(65, 20, c=32)
    out = resample_to_angular_grid(img, 1.0, (65, 65), 1.0)
    d = np.abs(out - img)
    assert d.max() < 0.35 and out.sum() == pytest.approx(img.sum(), rel=1e-3)
    assert d[32, 32] < 1e-12 and d[0, 0] < 1e-12


def test_bf_disk_radius_on_clean_disk():
    assert measure_bf_disk_radius(disk(128, 30.0, blur=1.0)) == pytest.approx(30.0, abs=0.6)


@pytest.mark.xfail(strict=True, reason="hot pixel breaks the 0.5*max threshold; fixed by the robust calibration (Stage 3)")
def test_bf_disk_radius_with_hot_pixel():
    img = disk(128, 30.0, blur=1.0); img[5, 5] = 50.0
    assert measure_bf_disk_radius(img) == pytest.approx(30.0, abs=0.6)


def test_square_tiles_remainder_goes_to_last_tile():
    m = torch.arange(80 * 80, dtype=torch.float64).reshape(80, 80)
    tiles = get_square_tiles(m, num_tiles=3, reduce=False)
    assert [tuple(t.shape) for t in tiles] == [(26, 26), (26, 26), (26, 28), (26, 26), (26, 26), (26, 28), (28, 26), (28, 26), (28, 28)]
    means = get_square_tiles(m.unsqueeze(0).repeat(2, 1, 1), num_tiles=3, reduce="mean")
    assert means.shape == (2, 9)


def test_solve_identity_and_clamp():
    pix = torch.tensor([[10.0], [1.0], [5.0]], dtype=torch.float64)
    pat = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float64)
    eps, delta = solve(pix, pat, eps_base=10, eps_c=0.5)
    assert torch.allclose(pix, pat * eps + delta)
    assert eps[0].item() == pytest.approx(10 ** 0.5) and eps[1].item() == pytest.approx(1.0) and eps[2].item() == 1.0


def test_sse_shapes():
    y = torch.rand(4, 9, dtype=torch.float64); t = torch.rand(9, dtype=torch.float64)
    assert SSE(y, t, 1, reduce=False).shape == (4,)
    assert SSE(y.view(4, 1, 1, 9), t.view(1, 9), 1, reduce=True).shape == (4, 1, 1)
