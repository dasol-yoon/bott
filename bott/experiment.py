"""Experimental PACBED: load -> preprocess (flip, dead pixels) -> calibrate (mrad/px, disk centre) -> crop.

The detector frame of BOTT is the experimental pattern after ``flip``. For data that PtyRAD reconstructs with
``meas_flipT: null`` (raw EMPAD/py4DSTEM arrays), ``flip: none`` is the right choice: rows = ky, cols = kx.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

FLIPS = {
    "none": lambda a: a,
    "ud": lambda a: a[::-1, :],
    "lr": lambda a: a[:, ::-1],
    "transpose": lambda a: a.T,
    "rot180": lambda a: a[::-1, ::-1],
    "antitranspose": lambda a: a[::-1, ::-1].T,
}


@dataclass
class ExpData:
    pattern: np.ndarray                 # (rows, cols) float64, cropped, detector frame
    vacuum: np.ndarray | None           # same crop, or None
    mrad_per_px: float
    center_px: tuple                    # fractional (row, col) of the optical axis in the cropped arrays
    info: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.pattern.shape


@lru_cache(maxsize=8)
def _load_cached(path: str, key, mtime: float) -> np.ndarray:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".npy":
        a = np.load(p)
    elif suf in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(p)
    elif suf in (".h5", ".hdf5", ".emd"):
        import h5py
        with h5py.File(p, "r") as f:
            if key is None:
                found = []
                f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim in (2, 3, 4) else None)
                key = max(found, key=lambda n: f[n].size)
            d = f[key]
            if d.ndim == 4:                                   # (scan_y, scan_x, ky, kx): mean over probe positions
                acc = np.zeros(d.shape[2:], np.float64)
                step = max(1, int(2**28 // (np.prod(d.shape[1:]) * d.dtype.itemsize)))
                for i in range(0, d.shape[0], step):
                    acc += d[i:i + step].astype(np.float64).sum((0, 1))
                a = acc / (d.shape[0] * d.shape[1])
            elif d.ndim == 3:
                a = d[()].astype(np.float64).mean(0)
            else:
                a = d[()]
    else:
        raise ValueError(f"unsupported pattern file type: {p}")
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{p}: expected a 2D pattern or a 3D/4D stack, got shape {a.shape}")
    return a


def load_pattern(spec) -> np.ndarray:
    """spec: {'path': str, 'key': str|None} or a path string. 4D stacks are averaged over probe positions."""
    if isinstance(spec, (str, Path)):
        spec = {"path": str(spec), "key": None}
    p = Path(spec["path"])
    return _load_cached(str(p), spec.get("key"), p.stat().st_mtime).copy()


def remove_dead_pixels(img, threshold=10.0):
    """Replace pixels deviating from their 3x3 median by more than ``threshold`` x the residual noise scale.

    The scale is the robust std of the residual (1.4826 MAD), floored at 2 % of the 99th-percentile intensity so
    that noise-free regions (MAD ~ 0) do not flag ordinary disk-edge pixels.
    """
    med = ndimage.median_filter(img, size=3, mode="nearest")
    r = img - med
    scale = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.02 * np.percentile(np.abs(img), 99), 1e-12)
    bad = np.abs(r) > threshold * scale
    out = img.copy()
    out[bad] = med[bad]
    return out, int(bad.sum())


def bf_disk(img, threshold=0.5, robust=True):
    """Radius [px] and centroid (row, col) of the bright-field disk.

    The disk is the largest connected region above ``threshold * ref``. ``ref`` is the maximum (legacy) or, with
    ``robust=True``, the 99.9th percentile after a 3x3 median filter, so isolated hot pixels cannot set the level.
    """
    img = np.asarray(img, dtype=float)
    ref = np.percentile(ndimage.median_filter(img, 3), 99.9) if robust else img.max()
    mask = img > threshold * ref
    lab, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("no bright-field disk found")
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    mask = lab == (np.argmax(sizes) + 1)
    if robust:
        mask = ndimage.binary_fill_holes(mask)
    r = float(np.sqrt(mask.sum() / np.pi))
    cy, cx = ndimage.center_of_mass(mask)
    return r, (float(cy), float(cx))


def crop_about(img, center, shape):
    """Integer crop of ``shape`` whose geometric centre is as close as possible to ``center``.

    Returns (crop, center_in_crop). The fractional centre is kept so no resampling of the data is needed.
    """
    out = []
    r0 = int(round(center[0] - (shape[0] - 1) / 2))
    c0 = int(round(center[1] - (shape[1] - 1) / 2))
    if r0 < 0 or c0 < 0 or r0 + shape[0] > img.shape[0] or c0 + shape[1] > img.shape[1]:
        raise ValueError(f"crop {shape} about {center} leaves the {img.shape} pattern")
    return img[r0:r0 + shape[0], c0:c0 + shape[1]], (center[0] - r0, center[1] - c0)


def load_experiment(cfg) -> ExpData:
    ex, cal = cfg["experiment"], cfg["calibration"]
    pp = ex["preprocess"]
    flip = FLIPS[pp["flip"]]
    pat = np.ascontiguousarray(flip(load_pattern(ex["pattern"])))
    vac = None if ex["vacuum"] is None else np.ascontiguousarray(flip(load_pattern(ex["vacuum"])))
    info = {"raw_shape": pat.shape, "flip": pp["flip"]}
    if pp["dead_pixels"]["method"] == "median":
        pat, info["dead_pixels_pattern"] = remove_dead_pixels(pat, pp["dead_pixels"]["threshold"])
        if vac is not None:
            vac, info["dead_pixels_vacuum"] = remove_dead_pixels(vac, pp["dead_pixels"]["threshold"])
    s = cal["sampling"]
    ref = vac if vac is not None else pat
    r, c = bf_disk(ref, s.get("threshold", 0.5), s.get("robust", True))
    info.update(bf_radius_px=r, bf_center_px=c)
    if s["method"] == "bf_disk":
        mrad = cal["convergence_angle_mrad"] / r
    else:
        mrad = float(s["mrad_per_px"])
    center = c if pp["center"] == "auto" else tuple(float(v) for v in pp["center"])
    if pp["crop"] is not None:
        shape = tuple(int(v) for v in pp["crop"])
        pat, center_c = crop_about(pat, center, shape)
        if vac is not None:
            vac, _ = crop_about(vac, center, shape)
    else:
        center_c = center
    info.update(mrad_per_px=mrad, center_in_crop=center_c)
    return ExpData(pattern=pat, vacuum=vac, mrad_per_px=float(mrad), center_px=tuple(center_c), info=info)
