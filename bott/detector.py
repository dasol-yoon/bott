"""Detector model: raw position-averaged PACBED (crystal frame, abTEM grid) -> experimental grid.

One area-weighted interpolation does rotation by theta, cropping and resampling: every output pixel is split into
``oversample**2`` sub-pixels, each sub-pixel centre is mapped back through the rotation onto the simulation grid
(bilinear), and the sub-pixels are averaged. Intensity per pixel is then scaled by the solid-angle ratio, so total
intensity inside the field of view is conserved. A Gaussian blur (sigma in experimental pixels) follows.

    P_D(k) = P_C(R(-theta) k),   k in (row, col) mrad about the optical axis (BOTT convention, conventions.py)
"""
from __future__ import annotations

import numpy as np

from bott.conventions import rotation_matrix


def _xp_of(a):
    try:
        import cupy
        return cupy.get_array_module(a)
    except Exception:
        return np


def _ndi(xp):
    if xp is np:
        from scipy import ndimage
    else:
        from cupyx.scipy import ndimage
    return ndimage


class Detector:
    def __init__(self, shape, mrad_per_px, center_px, oversample=8, blur_sigma_px=0.0):
        self.shape = tuple(int(v) for v in shape)
        self.s = float(mrad_per_px)
        self.center = tuple(float(v) for v in center_px)
        self.os = int(oversample)
        self.sigma = float(blur_sigma_px or 0.0)
        self._coords = {}

    def corner_radius_mrad(self):
        r = [max(abs(-0.5 - self.center[i]), abs(self.shape[i] - 0.5 - self.center[i])) for i in range(2)]
        return float(np.hypot(*r) * self.s)

    def max_angle_needed(self, margin_px=2.0):
        return self.corner_radius_mrad() + margin_px * self.s

    def coords(self, sim_shape, sim_sampling, theta_deg, xp=np):
        key = (tuple(sim_shape), tuple(np.round(sim_sampling, 12)), round(float(theta_deg), 12), xp.__name__)
        if key not in self._coords:
            M, N, o = self.shape[0], self.shape[1], self.os
            sub = (np.arange(o) + 0.5) / o - 0.5
            r = (np.arange(M)[:, None] + sub[None, :]).ravel() - self.center[0]         # (M*o,)
            c = (np.arange(N)[:, None] + sub[None, :]).ravel() - self.center[1]         # (N*o,)
            kr, kc = np.meshgrid(r * self.s, c * self.s, indexing="ij")                  # detector frame, mrad
            Rm = rotation_matrix(-theta_deg)
            qr = Rm[0, 0] * kr + Rm[0, 1] * kc                                           # crystal frame, mrad
            qc = Rm[1, 0] * kr + Rm[1, 1] * kc
            ir = qr / sim_sampling[0] + sim_shape[0] // 2
            ic = qc / sim_sampling[1] + sim_shape[1] // 2
            self._coords[key] = xp.asarray(np.stack([ir, ic]))
        return self._coords[key]

    def resample(self, P, sim_sampling, theta_deg=0.0):
        """P: (..., ny, nx) on the simulation grid (numpy or cupy). Returns (..., M, N) on the experimental grid."""
        xp = _xp_of(P)
        ndi = _ndi(xp)
        lead = P.shape[:-2]
        flat = P.reshape((-1,) + P.shape[-2:])
        cr = self.coords(P.shape[-2:], sim_sampling, theta_deg, xp)
        M, N, o = self.shape[0], self.shape[1], self.os
        out = xp.empty((flat.shape[0], M, N), dtype=xp.float64)
        for i in range(flat.shape[0]):
            fine = ndi.map_coordinates(flat[i].astype(xp.float64), cr, order=1, mode="constant", cval=0.0)
            out[i] = fine.reshape(M, o, N, o).mean(axis=(1, 3))
        out *= self.s ** 2 / (sim_sampling[0] * sim_sampling[1])
        return out.reshape(lead + (M, N))

    def blur(self, img, sigma=None):
        sigma = self.sigma if sigma is None else sigma
        if not sigma:
            return img
        xp = _xp_of(img)
        ndi = _ndi(xp)
        sig = (0,) * (img.ndim - 2) + (sigma, sigma)
        return ndi.gaussian_filter(img, sig)

    def __call__(self, P, sim_sampling, theta_deg=0.0):
        return self.blur(self.resample(P, sim_sampling, theta_deg))


def fit_blur_sigma(exp_vacuum, sim_vacuum_on_grid, sigmas=np.linspace(0.0, 2.5, 51)):
    """Least-squares sigma [px] such that blur(sim_vacuum) matches the experimental vacuum (both sum-normalised).

    Returns (sigma, residuals over the grid). Refined by a parabola through the three best grid points.
    """
    from scipy.ndimage import gaussian_filter
    e = exp_vacuum / exp_vacuum.sum()
    s0 = sim_vacuum_on_grid / sim_vacuum_on_grid.sum()
    res = np.array([np.sum((gaussian_filter(s0, sg) - e) ** 2) if sg > 0 else np.sum((s0 - e) ** 2) for sg in sigmas])
    i = int(np.clip(np.argmin(res), 1, len(sigmas) - 2))
    y0, y1, y2 = res[i - 1:i + 2]
    h = sigmas[1] - sigmas[0]
    den = y0 - 2 * y1 + y2
    best = sigmas[i] + (0.5 * h * (y0 - y2) / den if den > 0 else 0.0)
    return float(np.clip(best, sigmas[0], sigmas[-1])), res
