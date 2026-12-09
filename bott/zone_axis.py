"""Zone-axis (tilt) estimators that complement the 2-fold symmetry centre of bott.laue.

``bf_dip``: channelling-enhanced absorption. Electrons entering along the zone axis are channelled onto the atom
columns, where thermal diffuse scattering (TDS) is strongest, so the bright-field intensity has a broad minimum at the
zone-axis direction (anomalous absorption). The round-7 difference maps (static simulation - experiment) show it as a
spot at the BOTT zone axis inside the BF disk (scripts/analysis/session_za_overlay.py). The estimate is the minimum
of the pattern divided by the vacuum disk, smoothed well beyond the width of the Bragg lines, inside the disk.
It needs the zone axis inside the BF disk.

All positions are (row, col) pixels relative to ``center``; tilt = SIGN * position * mrad_per_px (bott.laue.SIGN).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing


def _disk(shape, center, radius):
    rr, cc = np.indices(shape)
    return np.hypot(rr - center[0], cc - center[1]) <= radius


def bf_dip(pattern, vacuum, center, bf_radius_px, sigma_px=3.0, margin_px=3.0, closing_px=5):
    """Minimum of smooth(closing(pattern / vacuum)) inside the BF disk (radius - margin).

    Returns (position (row, col) relative to center, info). A grey closing ``closing_px`` wide first removes dark
    features narrower than that, the Bragg deficit lines and their crossings, which would otherwise make deeper but
    sharper minima than the broad absorption dip. The ratio is then smoothed as a normalised convolution
    (smooth(ratio * m) / smooth(m), m = the disk), so the disk edge does not pull the minimum inward.
    info: dip = (median - minimum) / median of the smoothed ratio inside the disk (the dip magnitude, a fraction);
    z = dip over the robust spread.
    """
    p = np.asarray(pattern, float)
    v = np.asarray(vacuum, float)
    m = _disk(p.shape, center, bf_radius_px - margin_px) & (v > 0.5 * v.max())
    ratio = np.where(m, p / np.where(v > 0, v, 1.0), 0.0)
    if closing_px:
        filled = np.where(m, ratio, np.median(ratio[m]))           # no edge minimum from the zero outside the disk
        ratio = np.where(m, grey_closing(filled, size=(closing_px, closing_px)), 0.0)
    w = gaussian_filter(m.astype(float), sigma_px)
    s = gaussian_filter(ratio, sigma_px) / np.where(w > 1e-6, w, 1.0)
    inner = m & _disk(p.shape, center, bf_radius_px - margin_px - 0.5 * sigma_px)
    vals = np.where(inner, s, np.inf)
    i, j = np.unravel_index(np.argmin(vals), vals.shape)
    med = np.median(s[inner])
    mad = 1.4826 * np.median(np.abs(s[inner] - med)) + 1e-12
    # sub-pixel: parabola per axis
    di = dj = 0.0
    if np.isfinite(vals[i - 1, j]) and np.isfinite(vals[i + 1, j]):
        d = vals[i - 1, j] - 2 * vals[i, j] + vals[i + 1, j]
        di = 0.5 * (vals[i - 1, j] - vals[i + 1, j]) / d if d > 0 else 0.0
    if np.isfinite(vals[i, j - 1]) and np.isfinite(vals[i, j + 1]):
        d = vals[i, j - 1] - 2 * vals[i, j] + vals[i, j + 1]
        dj = 0.5 * (vals[i, j - 1] - vals[i, j + 1]) / d if d > 0 else 0.0
    pos = np.array([i + di - center[0], j + dj - center[1]])
    r_edge = bf_radius_px - margin_px - 0.5 * sigma_px - np.hypot(*pos)
    return pos, {"dip": float((med - s[i, j]) / med), "z": float((med - s[i, j]) / mad),
                 "edge_px": float(r_edge), "smoothed": s, "mask": inner}


# -- dark field: the complement of the BF methods, for zone axes far from (or outside) the BF disk -----------------
# Thermal diffuse scattering makes Kikuchi bands in the dark field. Each band is centred on the trace of a lattice
# plane, and every trace through a zone axis passes through it, so the band pattern is 2-fold symmetric about the zone
# axis of Si [110] and its lines run radially from it. Both are read with the BF disk (and its edge) masked out.

def _df_prepared(img, center, bf_radius_px, edge_px=4.0):
    from bott.laue import prepare
    hp, mask = prepare(img, center, bf_radius_px, edge_px=edge_px)
    rr, cc = np.indices(hp.shape)
    df = mask & (np.hypot(rr - center[0], cc - center[1]) > bf_radius_px + edge_px)
    return np.where(df, hp, 0.0), df


def df_twofold(img, center, bf_radius_px, search_px=50.0, min_overlap=0.1, norm="z"):
    """2-fold symmetry centre of the dark-field pattern (BF disk masked). Returns (position rel. to center, info)."""
    from bott.laue import significance, symmetry_map, symmetry_significance
    hp, m = _df_prepared(img, center, bf_radius_px)
    rows, cols, S, ov = symmetry_map(hp, m)
    if norm == "z":
        S = symmetry_significance(S, ov, m.sum())
    R, C = np.meshgrid(rows - center[0], cols - center[1], indexing="ij")
    ok = (ov >= min_overlap) & (np.hypot(R, C) <= search_px)
    Sm = np.where(ok, S, np.nan)
    i, j = np.unravel_index(np.nanargmax(Sm), Sm.shape)
    z, edge, prom = significance(Sm)
    return np.array([R[i, j], C[i, j]]), {"z": z, "edge": edge, "prominence": prom, "score": float(Sm[i, j])}


def df_lines(img, center, bf_radius_px, search_px=50.0, step_px=1.0):
    """Point the dark-field line field runs radially from (Kikuchi bands through the zone axis)."""
    from bott.laue import lines_score_map, significance
    hp, m = _df_prepared(img, center, bf_radius_px)
    off, S = lines_score_map(hp, m, center, search_px, step_px, mode="radial")
    yy, xx = np.meshgrid(off, off, indexing="ij")
    S = np.where(np.hypot(yy, xx) <= search_px, S, np.nan)
    i, j = np.unravel_index(np.nanargmax(S), S.shape)
    c0 = (center[0] + off[i], center[1] + off[j])
    o2, F = lines_score_map(hp, m, c0, 1.0, 0.25, mode="radial")
    k, l = np.unravel_index(np.argmax(F), F.shape)
    z, edge, prom = significance(S)
    return np.array([off[i] + o2[k], off[j] + o2[l]]), {"z": z, "edge": edge, "prominence": prom, "score": float(F.max())}
