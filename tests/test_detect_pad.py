"""Detection on a k-grid finer than the detector pixel (simulation.window_detect_pad) and a single detector PSF.

The detector blur is a property of the detector, in detector pixels: the simulated pattern is resampled onto the
detector grid and then blurred. That holds only if the simulated k-step is well below the detector pixel; otherwise
the bilinear resampling from the coarse simulation grid is itself a blur, and an auto-fitted sigma absorbs it (1758:
0.46 px at a 128 px window, 0.68 px on the full canvas). A window engine therefore zero-pads each detected exit wave
by p before its FFT (the same windowed wave, sampled p times finer in k), and sigma is fitted once against the
full-canvas vacuum.
"""
import numpy as np
import pytest

from bott.config import ConfigError, load_config
from bott.fastsim import detect_pad_factor
from tests.conftest import REPO, gpu_available

gpu = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]
OVR = ["simulation.thickness.max_A=60", "specimen.extent_A=[24,24]", "experiment.preprocess.crop=[48,48]",
       "bo.params.thickness_A=[10,60]", "simulation.scan.step_A=0.6", "simulation.engine=cupy"]


def test_detect_pad_factor_rule():
    assert detect_pad_factor(0.26, 1.0) == 1                  # full canvas on 1758
    assert detect_pad_factor(0.38, 1.0) == 1                  # 512 px window: below 0.4 detector px already
    assert detect_pad_factor(0.76, 1.0) == 2                  # 256 px
    assert detect_pad_factor(1.52, 1.0) == 4                  # 128 px
    assert detect_pad_factor((0.76, 0.79), 1.0) == 2          # the coarser axis decides
    assert detect_pad_factor(0.76, None) == 1                 # detector unknown: no padding


def test_window_detect_pad_validation():
    base = REPO / "configs/si_1758.yaml"
    for bad in ("0", "1.5", "big"):
        with pytest.raises(ConfigError, match="window_detect_pad"):
            load_config(base, OVR + [f"simulation.window_detect_pad={bad}"])
    for ok in ("auto", "1", "3"):
        load_config(base, OVR + [f"simulation.window_detect_pad={ok}"])


def _sim(*extra, detector_mrad_per_px=None):
    from bott.simulation import Simulator
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + list(extra))
    return Simulator(cfg, max_angle_mrad=40.0, detector_mrad_per_px=detector_mrad_per_px)


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
def test_padded_detection_is_the_same_wave_sampled_finer(p):
    """Zero-padding the real-space exit wave by p before the FFT: every p-th padded sample (from k = 0) equals the
    unpadded sample, the k-step is 1/p, and the intensity integral sum(I) dk^2 is unchanged."""
    s1 = _sim("simulation.window_px=96", "simulation.window_detect_pad=1")
    sp = _sim("simulation.window_px=96", f"simulation.window_detect_pad={p}")
    a, ap = s1.stack(1.5, -2.5, t_stop=60), sp.stack(1.5, -2.5, t_stop=60)
    A, Ap = a.numpy(), ap.numpy()
    assert np.allclose(np.asarray(ap.sampling_mrad) * p, a.sampling_mrad, rtol=1e-9)
    c, cp = (np.asarray(A.shape[-2:]) - 1) // 2, (np.asarray(Ap.shape[-2:]) - 1) // 2
    h = np.minimum(c, cp // p)
    sub = Ap[:, cp[0] - p * h[0]:cp[0] + p * h[0] + 1:p, cp[1] - p * h[1]:cp[1] + p * h[1] + 1:p]
    ref = A[:, c[0] - h[0]:c[0] + h[0] + 1, c[1] - h[1]:c[1] + h[1] + 1]
    assert np.abs(sub - ref).max() / ref.max() < 1e-4
    dk2, dk2p = np.prod(a.sampling_mrad), np.prod(ap.sampling_mrad)
    inner = lambda X, s: X.sum((-2, -1)) * s  # noqa: E731
    assert np.allclose(inner(Ap, dk2p), inner(A, dk2), rtol=2e-3)


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
def test_auto_pad_follows_the_detector_pixel():
    s = _sim("simulation.window_px=64", detector_mrad_per_px=1.0)
    e = s.fast_engine()
    assert max(e.angular_sampling) <= 0.4 * 1.0 + 1e-9 and e.pad >= 2
    assert _sim("simulation.window_px=64").fast_engine().pad == 1                  # no detector: no padding


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
def test_one_detector_sigma_for_every_window():
    """On 1758 the auto sigma fitted to the experimental vacuum is a detector constant: with padded detection the
    window engines' fits agree with the full canvas within 3 %, and the forward model uses the full-canvas fit for
    both engines. (Unpadded: 0.56 / 0.61 px at 192 / 256 px against 0.68. A 128 px window, 12.8 A, also cuts the
    vacuum probe's tails in real space, a window error padding cannot remove: 0.74 px.)"""
    from bott.experiment import load_experiment
    from bott.forward import ForwardModel
    sig = {}
    for w in ("192", "256", "null"):
        cfg = load_config(REPO / "configs/si_1758.yaml", ["simulation.engine=cupy", f"simulation.window_px={w}",
                                                         "postprocess.detector_blur=auto"])
        fm = ForwardModel(cfg, load_experiment(cfg))
        sig[w] = (fm.det.sigma, fm.sigma_exact, fm.fit_blur(exact=False)[0])
    print(sig)
    full = sig["null"][0]
    for w, (s, s_exact, s_window) in sig.items():
        assert s == pytest.approx(full, rel=1e-6) and s_exact == pytest.approx(full, rel=1e-6)
        assert s_window == pytest.approx(full, rel=0.03)
