"""Initial object tilt from the Laue-circle geometry of a PACBED.

Geometry (small angles, all angles in mrad in the detector frame, origin at the BF-disk centre = the optic axis):

- A crystal tilted off its zone axis by the vector tau places the zone-axis direction at c on the detector
  (c = -tau or +tau depending on the frame; fixed numerically against the forward model in tests/test_laue.py).
- For one incident direction q, the Ewald sphere cuts the zero-order Laue zone (ZOLZ) plane in the Laue circle:
  centred on c, through q. Reflections q + lambda g on that circle are excited (zero excitation error).
- Equivalently, reflection g is excited for incident directions on the line (q - c) . g_hat = -lambda |g| / 2
  (a deficit line inside the BF disk) and sends intensity to the parallel excess line (p - c) . g_hat = +lambda |g| / 2.
  All these lines are tangent to circles of radius lambda |g| / 2 around c, so a PACBED, the sum over the whole
  disk of incident directions, shows Bragg lines whose envelopes are arcs concentric about c: the Laue arcs.

The tilt therefore follows from the centre of those arcs. Two estimators on the log, high-passed pattern with the
BF-disk edge (itself a circle about the origin) masked out:

- ``laue``: concentricity. For a candidate centre c, average the pattern azimuthally about c; arcs concentric
  about c survive the average, everything else cancels. Score = fraction of the pattern's variance kept by the
  radial profile; maximised over c (coarse grid, then refined).
- ``symmetry``: the 2-fold axis. Si [110] (2mm) is centrosymmetric about the zone axis, so the pattern matches its
  180-degree rotation about c; normalised correlation of the pattern with itself through every half-pixel centre
  at once, by FFT convolution.

The estimate seeds the BO (``bo.tilt_init: laue``); it is not a measurement.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def prepare(img, center, bf_radius_px, edge_px=4.0, sigma_px=3.0, r_max_px=None):
    """Log, high-passed pattern and the mask of pixels used (off the BF-disk edge, inside r_max).

    Everything concentric about the BF-disk centre (the disk edge and its high-pass halo, the radial fall-off of the
    dark field) is removed by subtracting the azimuthal mean about that centre; otherwise it outweighs the arcs."""
    img = np.asarray(img, np.float64)
    pos = img[img > 0]
    floor = np.percentile(pos, 1) if pos.size else 1e-12
    L = np.log(np.clip(img, floor, None))
    hp = L - gaussian_filter(L, sigma_px, mode="nearest")
    rr, cc = np.indices(img.shape, dtype=np.float64)
    r = np.hypot(rr - center[0], cc - center[1])
    mask = np.abs(r - bf_radius_px) > edge_px
    if r_max_px is not None:
        mask &= r <= r_max_px
    b = (r / 0.5).astype(np.int64)
    n = np.bincount(b[mask], minlength=b.max() + 1)
    sm = np.bincount(b[mask], hp[mask], minlength=b.max() + 1)
    hp = hp - np.where(n[b] > 0, sm[b] / np.maximum(n[b], 1), 0.0)
    # the BF-disk interior is far brighter than the dark field: standardise the two regions separately
    for m in (mask & (r < bf_radius_px), mask & (r > bf_radius_px)):
        if m.sum() > 10:
            hp[m] = (hp[m] - hp[m].mean()) / (hp[m].std() + 1e-12)
    hp[~mask] = 0.0
    return hp, mask


def concentric_score(hp, mask, c_rc, r_min_px=2.0, bin_px=0.5):
    """Fraction of the masked pattern's variance kept by its azimuthal average about c (row, col) in pixels."""
    rr, cc = np.nonzero(mask)
    v = hp[rr, cc]
    r = np.hypot(rr - c_rc[0], cc - c_rc[1])
    keep = r >= r_min_px
    b = (r[keep] / bin_px).astype(np.int64)
    n = np.bincount(b)
    s = np.bincount(b, weights=v[keep])
    good = n >= 6                                        # an arc needs some azimuthal extent to count
    return float((s[good] ** 2 / n[good]).sum() / ((v[keep] ** 2).sum() + 1e-12))


def concentric_map(hp, mask, center, search_px, step_px=1.0):
    off = np.arange(-search_px, search_px + 1e-9, step_px)
    S = np.array([[concentric_score(hp, mask, (center[0] + a, center[1] + b)) for b in off] for a in off])
    return off, S


def symmetry_map(hp, mask):
    """Normalised correlation of hp with its 180-degree rotation about every half-pixel centre.

    Returns (centres (n,) row coords, (m,) col coords in pixels, score map, overlap fraction map)."""
    a = hp * mask
    m = mask.astype(np.float64)
    num = fftconvolve(a, a, mode="full")                 # sum_p a(p) a(2c - p) at index 2c
    den = fftconvolve(a ** 2, m, mode="full")            # sum over the overlap of a(p)^2 (symmetric in p <-> 2c - p)
    ov = fftconvolve(m, m, mode="full")
    score = num / (den + 1e-12)
    rows = np.arange(num.shape[0]) / 2.0
    cols = np.arange(num.shape[1]) / 2.0
    return rows, cols, score, ov / m.sum()


def line_field(hp, mask, sigma_d=1.0, sigma_i=2.0):
    """Local line orientation from the structure tensor: double-angle unit vectors (cos 2phi, sin 2phi) of the line
    direction (x = col, y = row) and the anisotropy weight, on the masked pixels."""
    gy = gaussian_filter(hp, sigma_d, order=(1, 0))
    gx = gaussian_filter(hp, sigma_d, order=(0, 1))
    m = mask.astype(np.float64)
    Jxx, Jyy, Jxy = (gaussian_filter(a * m, sigma_i) for a in (gx * gx, gy * gy, gx * gy))
    a, b = Jxx - Jyy, 2 * Jxy
    n = np.hypot(a, b) + 1e-12
    return -a / n, -b / n, n * m                      # line direction = gradient direction + 90 deg


def lines_score_map(hp, mask, center, search_px, step_px=1.0, r_min_px=3.0, mode="both"):
    """How well the line field points at (radial) or wraps around (tangential) each candidate centre.

    mean over pixels of w * cos^2(2 Delta) (mode both: radial Bragg lines and their arc envelopes alike; random
    orientations give 1/2) or of w * cos(2 Delta) (mode radial), Delta = line direction - direction to c."""
    c2, s2, w = line_field(hp, mask)
    rr, cc = np.nonzero(w > np.percentile(w[mask], 50))
    c2, s2, w = c2[rr, cc], s2[rr, cc], w[rr, cc]
    off = np.arange(-search_px, search_px + 1e-9, step_px)
    S = np.empty((len(off), len(off)))
    for i, a in enumerate(off):
        dy = rr[None, :] - (center[0] + a)
        dx = cc[None, :] - (center[1] + off[:, None])
        r2 = dx ** 2 + dy ** 2 + 1e-12
        cos2, sin2 = (dx ** 2 - dy ** 2) / r2, 2 * dx * dy / r2     # double angle of the radial direction
        cd = c2[None] * cos2 + s2[None] * sin2
        v = cd ** 2 if mode == "both" else cd
        ww = np.where(r2 >= r_min_px ** 2, w[None], 0.0)
        S[i] = (ww * v).sum(1) / ww.sum(1)
    return off, S


def symmetry_significance(S, ov, n_mask):
    """2-fold score as a significance: under noise the overlap-normalised correlation S spreads as ~ sqrt(2 / N),
    N = number of overlapping pixels, so S * sqrt(N / 2) ranks centres by how unlikely their score is by chance.
    Without it the score spikes where the overlap is small (the ends of the allowed region), which is where the
    round-7 estimate landed on the wide-tilt datasets."""
    return S * np.sqrt(np.maximum(ov * n_mask, 1.0) / 2.0)


def zone_axis_position(img, center, bf_radius_px, method="laue", search_mrad=40.0, mrad_per_px=1.0,
                       min_overlap=0.25, norm="overlap"):
    """Zone-axis position c (row, col) in pixels relative to ``center``, and the score map, by ``method``.

    ``norm`` (symmetry only): overlap = round-7 overlap-normalised correlation; z = its significance
    (:func:`symmetry_significance`)."""
    hp, mask = prepare(img, center, bf_radius_px)
    search_px = search_mrad / mrad_per_px
    if method == "laue":
        off, S = concentric_map(hp, mask, center, search_px, step_px=1.0)
        i, j = np.unravel_index(np.argmax(S), S.shape)
        c0 = np.array([center[0] + off[i], center[1] + off[j]])
        # fine grid around the coarse maximum, then a parabola per axis
        fine = np.arange(-1.0, 1.0 + 1e-9, 0.25)
        F = np.array([[concentric_score(hp, mask, (c0[0] + a, c0[1] + b)) for b in fine] for a in fine])
        k, l = np.unravel_index(np.argmax(F), F.shape)
        c1 = c0 + [fine[k], fine[l]]                    # (a parabolic refinement was worse: the score is bumpy)
        return np.array([c1[0] - center[0], c1[1] - center[1]]), {"offsets_px": off, "score": S, "best": float(F.max())}
    if method in ("lines", "lines_radial"):
        mode = "both" if method == "lines" else "radial"
        off, S = lines_score_map(hp, mask, center, search_px, 1.0, mode=mode)
        i, j = np.unravel_index(np.argmax(S), S.shape)
        c0 = np.array([center[0] + off[i], center[1] + off[j]])
        fine = np.arange(-1.0, 1.0 + 1e-9, 0.25)
        o2, F = lines_score_map(hp, mask, c0, 1.0, 0.25, mode=mode)
        k, l = np.unravel_index(np.argmax(F), F.shape)
        c1 = c0 + [o2[k], o2[l]]
        return np.array([c1[0] - center[0], c1[1] - center[1]]), {"offsets_px": off, "score": S, "best": float(F.max())}
    if method == "symmetry":
        rows, cols, S, ov = symmetry_map(hp, mask)
        if norm == "z":
            S = symmetry_significance(S, ov, mask.sum())
        R, C = np.meshgrid(rows - center[0], cols - center[1], indexing="ij")
        ok = (ov >= min_overlap) & (np.hypot(R, C) <= search_px)
        Sm = np.where(ok, S, -np.inf)
        i, j = np.unravel_index(np.argmax(Sm), Sm.shape)
        di = dj = 0.0
        if 0 < i < S.shape[0] - 1 and np.isfinite(Sm[i - 1, j]) and np.isfinite(Sm[i + 1, j]):
            d = Sm[i - 1, j] - 2 * Sm[i, j] + Sm[i + 1, j]
            di = 0.5 * (Sm[i - 1, j] - Sm[i + 1, j]) / d * 0.5 if d < 0 else 0.0
        if 0 < j < S.shape[1] - 1 and np.isfinite(Sm[i, j - 1]) and np.isfinite(Sm[i, j + 1]):
            d = Sm[i, j - 1] - 2 * Sm[i, j] + Sm[i, j + 1]
            dj = 0.5 * (Sm[i, j - 1] - Sm[i, j + 1]) / d * 0.5 if d < 0 else 0.0
        return np.array([R[i, j] + di, C[i, j] + dj]), {"rows_px": rows - center[0], "cols_px": cols - center[1],
                                                         "score": np.where(ok, S, np.nan), "best": float(Sm[i, j])}
    raise ValueError(f"method must be laue or symmetry, got {method!r}")


# Detector-frame zone-axis position c (row, col) -> BOTT object tilt (tilt_y, tilt_x): c = SIGN * (tilt_y, tilt_x).
# Fixed by frozen-phonon simulations of known tilt (method symmetry, tests/test_laue.py) and by the BO fits of Si
# 1758/1804-1808 (same sign on both axes; -1 would put the estimate 9-10 mrad from them). Static patterns cannot fix it.
SIGN = 1.0
# Arcs present: peak of the concentricity map this many robust standard deviations above its median, and at least
# EDGE_PX inside the search box. Session 2026-09-09: z = 6.8-14 for the visibly tilted 1816-1822, <= 4.8 otherwise.
Z_MIN, EDGE_PX, PROM_MIN = 6.0, 5, 1.6


def significance(score_map, sep_steps=5):
    """(z, edge, prominence) of a score map's maximum.

    z: (max - median) / MAD. edge: distance of the peak, in grid steps, from the nearest cell outside the searched
    region (NaN, or the array border), so a maximum on a circular search boundary counts as at the edge.
    prominence: (max - median) / (runner-up - median), the runner-up being the best cell >= ``sep_steps`` away from
    the peak. A real zone axis gives one isolated peak; noise or a pattern without arcs gives several of similar
    height (Si session 20260909: 1.1-1.5 for sets whose maximum sits on the search boundary, 2.1-4.4 for clear ones).
    """
    S = np.asarray(score_map, float)
    fin = np.isfinite(S)
    med = np.nanmedian(S)
    mad = 1.4826 * np.nanmedian(np.abs(S - med)) + 1e-12
    i, j = np.unravel_index(np.nanargmax(S), S.shape)
    inside = np.pad(fin, 1, constant_values=False)
    edge = int(ndimage.distance_transform_edt(inside)[i + 1, j + 1]) - 1
    yy, xx = np.indices(S.shape)
    far = fin & (np.maximum(abs(yy - i), abs(xx - j)) >= sep_steps)
    second = S[far].max() if far.any() else med
    prom = float((S[i, j] - med) / max(second - med, 1e-12))
    return float((S[i, j] - med) / mad), edge, prom


def estimate_tilt(img, center, bf_radius_px, mrad_per_px, method="laue", search_mrad=40.0, min_overlap=0.25,
                  norm="overlap"):
    """Detector-frame object tilt (tilt_y, tilt_x) in mrad from the Laue-arc (or 2-fold) centre of a PACBED.

    ``info['significant']`` says whether a centre was found: z >= Z_MIN, the peak >= EDGE_PX steps inside the searched
    region and prominence >= PROM_MIN over the runner-up (see :func:`significance`); otherwise the position is
    meaningless and callers should keep their own prior. On the Si session of 2026-09-09 the gate passes 15/32 sets
    with method symmetry and 1/32 with laue; on simulations it passes 2/34 frozen-phonon cases (both right) and
    rejects every static one."""
    c_px, info = zone_axis_position(img, center, bf_radius_px, method=method, search_mrad=search_mrad,
                                    mrad_per_px=mrad_per_px, min_overlap=min_overlap, norm=norm)
    c = c_px * mrad_per_px
    z, edge, prom = significance(info["score"])
    info.update({"method": method, "zone_axis_mrad": c.tolist(), "z": z, "edge_steps": edge, "prominence": prom,
                 "significant": bool(z >= Z_MIN and edge >= EDGE_PX and prom >= PROM_MIN)})
    return float(SIGN * c[0]), float(SIGN * c[1]), info
