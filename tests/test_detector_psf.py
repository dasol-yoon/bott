"""The detector blur, in detector pixels, and the window engine's own k-blur (round 9).

The simulated pattern is resampled onto the detector grid and then blurred. With detector_blur auto, sigma is fitted
to the experimental vacuum. Two terms are kept apart:

    sigma_detector  the detector PSF: the fit against the full-canvas simulation (k-step 0.26 detector px on 1758),
                    the same whatever engine or window runs the fit
    sigma_window    the window engine's own blur, from sampling the pattern on its coarser k-grid (k-step 1/window):
                    sigma_applied^2 + sigma_window^2 = sigma_detector^2, 0 on the full canvas

The window engine applies sigma_applied (its own fit), which absorbs its k-blur: against the full canvas this beats
applying sigma_detector to it (1758, 219 A: model error 15-20 % lower; tilt_x unbiased at 128 / 192 px instead of
-0.50 / -0.25 mrad; scripts/synthetic/bench_detect_pad.py).
"""
import numpy as np
import pytest

from bott.config import load_config
from tests.conftest import REPO, gpu_available

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]


def _fm(window):
    from bott.experiment import load_experiment
    from bott.forward import ForwardModel
    cfg = load_config(REPO / "configs/si_1758.yaml", ["simulation.engine=cupy", f"simulation.window_px={window}",
                                                     "postprocess.detector_blur=auto"])
    return ForwardModel(cfg, load_experiment(cfg))


def test_detector_sigma_is_the_full_canvas_fit_for_every_window():
    fms = {w: _fm(w) for w in ("192", "256", "null")}
    full = fms["null"]
    assert full.sigma_detector == pytest.approx(0.68, abs=0.02)
    assert full.sigma_window == 0.0 and full.det.sigma == full.sigma_detector
    for w in ("192", "256"):
        fm = fms[w]
        assert fm.sigma_detector == pytest.approx(full.sigma_detector, rel=1e-6)
        assert fm.det.sigma < fm.sigma_detector
        assert fm.det.sigma ** 2 + fm.sigma_window ** 2 == pytest.approx(fm.sigma_detector ** 2, rel=1e-9)
    # the coarser the window's k-grid, the larger its own blur
    assert fms["192"].sigma_window > fms["256"].sigma_window > 0


def test_fixed_sigma_is_the_detector_sigma():
    from bott.experiment import load_experiment
    from bott.forward import ForwardModel
    cfg = load_config(REPO / "configs/si_1758.yaml", ["simulation.engine=cupy", "simulation.window_px=256",
                                                     "postprocess.detector_blur={sigma_px: 0.7}"])
    fm = ForwardModel(cfg, load_experiment(cfg))
    assert fm.sigma_detector == fm.det.sigma == 0.7 and fm.sigma_window == 0.0
