"""Forward model: (thickness, tilt_y, tilt_x, theta) in the detector frame -> pattern on the experimental grid.

    tau_C = R(-theta) tau_D                         (conventions.detector_to_crystal_tilt)
    P_C   = Simulator.stack(tau_C)                  (upright crystal, all exit planes, raw abTEM grid)
    P_D   = Detector(P_C, theta)                    (rotate by +theta, crop, resample, blur)
    pattern(t) = linear interpolation of P_D between the two exit planes around t, times the intensity scale
"""
from __future__ import annotations

import logging
from collections import OrderedDict

import numpy as np

from bott.conventions import detector_to_crystal_tilt
from bott.detector import Detector, fit_blur_sigma
from bott.simulation import Simulator

log = logging.getLogger(__name__)


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


class ForwardModel:
    def __init__(self, cfg, exp, cache_size=8):
        self.cfg, self.exp = cfg, exp
        pp = cfg["postprocess"]
        self.det = Detector(exp.shape, exp.mrad_per_px, exp.center_px, oversample=pp["resample"]["oversample"])
        vc = exp.vacuum_center_px if exp.vacuum_center_px is not None else exp.center_px
        self.det_vac = Detector(exp.shape, exp.mrad_per_px, vc, oversample=pp["resample"]["oversample"])
        ma = cfg["simulation"]["max_angle_mrad"]
        self.max_angle = self.det.max_angle_needed() if ma == "auto" else float(ma)
        if self.max_angle < self.det.corner_radius_mrad():
            raise ValueError(f"simulation.max_angle_mrad = {self.max_angle} does not cover the experimental field of "
                             f"view (corner radius {self.det.corner_radius_mrad():.1f} mrad)")
        self.sim = Simulator(cfg, self.max_angle)
        self.mode = pp["intensity"]["mode"]
        self.scale = float(pp["intensity"]["scale"])
        self._cache = OrderedDict()
        self._sigma_exact = None
        self.cache_size = cache_size
        self.n_sim = 0
        blur = pp["detector_blur"]
        if blur in (None, "none"):
            self.det.sigma = 0.0
        elif blur == "auto":
            self.det.sigma, _ = self.fit_blur()
            log.info(f"detector blur (auto, fitted to the vacuum reference): sigma = {self.det.sigma:.3f} px")
        else:
            self.det.sigma = float(blur["sigma_px"])

    # -- references ---------------------------------------------------------------------------------------------
    def sim_vacuum(self, blurred=True, exact=False):
        """Simulated vacuum on the experimental vacuum's own grid (its disk centre; a separate scan).
        exact: from the full-canvas engine, blurred with its own fitted sigma (see sigma_exact)."""
        vac, samp = self.sim.vacuum(exact=exact)
        self.det_vac.sigma = self.sigma_exact if (exact and blurred) else self.det.sigma
        out = self.det_vac.resample(vac, samp, 0.0)
        return _np(self.det_vac.blur(out) if blurred else out)

    def fit_blur(self, exact=False):
        if self.exp.vacuum is None:
            raise ValueError("detector_blur = auto needs an experimental vacuum reference")
        return fit_blur_sigma(self.exp.vacuum, self.sim_vacuum(blurred=False, exact=exact))

    @property
    def sigma_exact(self):
        """Detector blur for the full-canvas engine: the detector PSF (sigma_detector). With detector_blur auto and a
        simulator window the two differ: the window's coarser k-grid already softens the disk edge, so its fitted
        sigma is smaller (1758: 0.61 px at 256 px against 0.68 px on the full canvas; see sigma_window). Otherwise
        the same sigma."""
        if self._sigma_exact is None:
            auto = self.cfg["postprocess"]["detector_blur"] == "auto"
            windowed = self.sim.engine == "cupy" and self.sim.window_px() is not None
            self._sigma_exact = self.fit_blur(exact=True)[0] if (auto and windowed) else self.det.sigma
        return self._sigma_exact

    @property
    def sigma_detector(self):
        """The detector PSF, sigma in detector pixels: with detector_blur auto, the fit against the full-canvas
        simulation (finely sampled in k), whatever engine or window runs; otherwise the configured sigma."""
        return self.sigma_exact

    @property
    def sigma_window(self):
        """The window engine's own blur in detector pixels, from sampling the pattern on its coarser k-grid (k-step
        1/window): sigma_applied^2 + sigma_window^2 = sigma_detector^2 (1758: 0.30 px at 256, 0.39 px at 192). The
        window engine applies its own fit, sigma_applied = det.sigma, which absorbs it. 0 on the full canvas or
        with a fixed sigma."""
        return float(np.sqrt(max(self.sigma_detector ** 2 - self.det.sigma ** 2, 0.0)))

    def target(self, exp=None, exact=False):
        """The experimental pattern (``exp``, default the one this model was built for) in the units of
        :meth:`pattern` (float64). exact: in the units of the full-canvas engine (stack(exact=True))."""
        exp = self.exp if exp is None else exp
        g = exp.pattern.astype(np.float64)
        if self.mode == "vacuum_calibrated":
            return g / exp.vacuum_counts * self.sim_vacuum(exact=exact).sum() * self.scale
        if self.mode == "sum":
            return g / g.sum() * self.scale
        return g

    def _finish(self, P):
        if self.mode == "sum":
            P = P / P.sum(axis=(-2, -1), keepdims=True)
        return P * self.scale

    # -- simulation -----------------------------------------------------------------------------------------------
    def raw_stack(self, tilt_y_c, tilt_x_c, t_stop):
        key = (round(tilt_y_c, 9), round(tilt_x_c, 9))
        st = self._cache.get(key)
        if st is None or st.thickness_A[-1] < min(t_stop, self.sim.t_max) - 1e-6:
            st = self.sim.stack(tilt_y_c, tilt_x_c, t_stop)
            self.n_sim += 1
            self._cache[key] = st
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return st

    def stack(self, tilt_y, tilt_x, theta=0.0, t_stop=None, exact=False):
        """All exit planes up to t_stop on the experimental grid: (patterns (n, M, N) float64, thickness (n,)).
        exact: the full-canvas engine even when simulation.window_px is set (not cached)."""
        t_stop = self.sim.t_max if t_stop is None else t_stop
        tyc, txc = detector_to_crystal_tilt(tilt_y, tilt_x, theta)
        st = self.sim.stack(tyc, txc, t_stop, exact=True) if exact else self.raw_stack(tyc, txc, t_stop)
        n = int(np.searchsorted(st.thickness_A, t_stop - 1e-6)) + 1
        if exact:
            s0, self.det.sigma = self.det.sigma, self.sigma_exact
            try:
                P = self.det(st.patterns[:n], st.sampling_mrad, theta)
            finally:
                self.det.sigma = s0
        else:
            P = self.det(st.patterns[:n], st.sampling_mrad, theta)
        return self._finish(_np(P)), st.thickness_A[:n]

    def pattern(self, thickness, tilt_y, tilt_x, theta=0.0):
        """Pattern at an arbitrary thickness: linear interpolation between neighbouring exit planes."""
        tyc, txc = detector_to_crystal_tilt(tilt_y, tilt_x, theta)
        st = self.raw_stack(tyc, txc, thickness)
        t = st.thickness_A
        i = int(np.clip(np.searchsorted(t, thickness) - 1, 0, len(t) - 2))
        w = float(np.clip((thickness - t[i]) / (t[i + 1] - t[i]), 0.0, 1.0))
        pair = self.det(st.patterns[i:i + 2], st.sampling_mrad, theta)
        P = (1 - w) * pair[0] + w * pair[1]
        return self._finish(_np(P))
