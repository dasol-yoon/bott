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
    vacuum_center_px: tuple | None = None   # the vacuum disk's own centre in the same crop (a separate scan)
    dose_scale: float = 1.0             # probe current at the pattern's time relative to the shape vacuum's

    @property
    def vacuum_counts(self):
        """Vacuum counts that calibrate the pattern: the cropped vacuum's sum, corrected for probe-current drift."""
        return None if self.vacuum is None else float(self.vacuum.sum()) * self.dose_scale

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


def bf_disk_edge(img, n_rays=360, iterations=3):
    """Radius [px] and centre (row, col) of the bright-field disk from its edge: least-squares circle through the
    local half-maximum crossing of the edge along radial rays.

    The crossing is taken halfway between the profile's own inside level (linear fit over 0.72-0.9 r, extrapolated to
    the edge) and outside level (1.1-1.3 r), so a brightness gradient across the disk (dynamical contrast, tilt) does not move it, unlike the
    threshold centroid of :func:`bf_disk`. This is the centre of choice for a specimen pattern.
    """
    img = np.asarray(img, dtype=float)
    r, c = bf_disk(img, 0.2, True)                 # low threshold: a coarse start that keeps the dim side
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    for _ in range(iterations):
        rs = np.linspace(0.7 * r, 1.35 * r, int(16 * r))
        y = c[0] + np.outer(np.sin(ang), rs)
        x = c[1] + np.outer(np.cos(ang), rs)
        v = ndimage.map_coordinates(img, [y.ravel(), x.ravel()], order=1, mode="nearest").reshape(y.shape)
        m_in = (rs > 0.72 * r) & (rs < 0.9 * r)
        Ain = np.c_[np.ones(m_in.sum()), rs[m_in] - r]
        coef = np.linalg.lstsq(Ain, v[:, m_in].T, rcond=None)[0]             # inside level, linear, at rs = r
        outside = np.median(v[:, (rs > 1.1 * r) & (rs < 1.3 * r)], 1)
        half = 0.5 * (coef[0] + outside)[:, None]
        band = (rs > 0.85 * r) & (rs < 1.15 * r)
        above = (v >= half) & band
        idx = np.where(above.any(1), band.size - 1 - np.argmax(above[:, ::-1], 1), -1)   # last point above half
        ok = (idx > 0) & (idx < len(rs) - 1)
        i = idx[ok]
        v0, v1 = v[ok, i], v[ok, i + 1]
        f = np.clip((v0 - half[ok, 0]) / np.where(v0 != v1, v0 - v1, 1), 0, 1)
        re = rs[i] + f * (rs[1] - rs[0])
        py, px = c[0] + re * np.sin(ang[ok]), c[1] + re * np.cos(ang[ok])
        A = np.c_[2 * py, 2 * px, np.ones(len(py))]
        yc, xc, k = np.linalg.lstsq(A, py ** 2 + px ** 2, rcond=None)[0]
        r, c = float(np.sqrt(k + yc ** 2 + xc ** 2)), (float(yc), float(xc))
    return r, c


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


def parse_time(t) -> float:
    """'HH:MM' or 'HHMM' (or an int HHMM) -> minutes since midnight."""
    t = str(t).strip().replace(":", "")
    if not t.isdigit() or len(t) not in (3, 4):
        raise ValueError(f"time must be HH:MM or HHMM, got {t!r}")
    return int(t[:-2]) * 60 + int(t[-2:])


def interpolate_counts(t, times, counts) -> float:
    """Linear interpolation of counts in time; constant (nearest reference) outside the references' range."""
    o = np.argsort(times)
    return float(np.interp(t, np.asarray(times, float)[o], np.asarray(counts, float)[o]))


def _total_counts(spec, dead):
    a = load_pattern(spec)
    if dead["method"] == "median":
        a = remove_dead_pixels(a, dead["threshold"])[0]
    return float(a.sum())


def _dose_scale(ex, dead):
    d = ex.get("dose")
    if d is None:
        return 1.0, None
    t = parse_time(d["time"])
    refs = sorted(d["references"], key=lambda r: parse_time(r["time"]))
    times = [parse_time(r["time"]) for r in refs]
    i = int(np.searchsorted(times, t))
    used = sorted({max(i - 1, 0), min(i, len(refs) - 1)})      # the bracketing references (or the nearest one)
    counts = {j: _total_counts(refs[j], dead) for j in used}
    c = interpolate_counts(t, [times[j] for j in used], [counts[j] for j in used])
    c_vac = _total_counts(ex["vacuum"], dead)
    info = {"time": d["time"], "references_used": [refs[j]["time"] for j in used],
            "reference_counts": [counts[j] for j in used], "interpolated_counts": c, "shape_vacuum_counts": c_vac}
    return c / c_vac, info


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
    info.update(bf_radius_edge_px=bf_disk_edge(ref)[0])
    vac_center = bf_disk_edge(vac)[1] if vac is not None else None
    if pp["center"] == "auto":                     # the specimen pattern's own disk (scans can differ by ~0.3 px)
        center = bf_disk_edge(pat)[1]
    elif pp["center"] == "vacuum":
        if vac_center is None:
            raise ValueError("experiment.preprocess.center = vacuum needs experiment.vacuum")
        center = vac_center
    else:
        center = tuple(float(v) for v in pp["center"])
    info.update(center_raw_px=center, vacuum_center_raw_px=vac_center)
    if pp["crop"] is not None:
        shape = tuple(int(v) for v in pp["crop"])
        pat, center_c = crop_about(pat, center, shape)
        off = (center[0] - center_c[0], center[1] - center_c[1])
        if vac is not None:
            vac = vac[int(off[0]):int(off[0]) + shape[0], int(off[1]):int(off[1]) + shape[1]]
    else:
        center_c, off = center, (0, 0)
    vac_c = None if vac_center is None else (vac_center[0] - off[0], vac_center[1] - off[1])
    info.update(mrad_per_px=mrad, center_in_crop=center_c)
    scale, dinfo = _dose_scale(ex, pp["dead_pixels"])
    if dinfo is not None:
        info["dose"] = {**dinfo, "dose_scale": scale}
    return ExpData(pattern=pat, vacuum=vac, mrad_per_px=float(mrad), center_px=tuple(center_c), info=info,
                   vacuum_center_px=None if vac_c is None else tuple(vac_c), dose_scale=float(scale))
