"""Thickness and residual lean of a PtyRAD object, for a box deeper than the crystal (round 10: 50 nm for all).

Depth profile: each slice's projection onto the lateral pattern of the crystal. The pattern is the sum of the other
slices, so a slice never matches its own noise; the noise of an empty slice averages out and its projection is ~0.
(The standard deviation per slice, rounds 7-8, keeps the noise: empty slices reach half the peak, and its half
maximum spans the whole box.)
    thickness   between the crossings of half the crystal's typical brightness: the median of the profile between the
                crossings, found by iteration (edges). For an evenly bright crystal that is the FWHM. Where the bottom
                is 2-4 times brighter than the top, as in most of round 10, half of the peak cuts real crystal off the
                faint end: on simulated slabs of 20 and 38 nm it reads up to 46 % thin, this within -6/+9 %.
    thickness_halfpeak  the plain FWHM, for comparison
    contained   the profile falls below that level at least MARGIN slices from the top and the bottom
    lean        lateral shift of each slice inside the FWHM (the bright part) against the middle one, from the phases of the crystal's
                strongest reflections (lattice_shifts), Theil-Sen slope over depth (mep_reference.lean_tilt). It is
                the residual after the fixed BOTT tilt, (y, x) in mrad. lean_spread: half the difference between the
                slopes of the upper and lower halves (a bent column has no single lean).
                Rounds 7-8 used skimage's phase_cross_correlation with its default whitening, which gives every
                frequency the same weight; on a lattice nearly all of them are empty and it reads ~0.1-0.4 mrad of a
                true 2 mrad (tests/test_ptyrad_r10_readout.py). Those leans are too small.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "calibrate"))
MARGIN = 2


def load(model, margin=10):
    """(phase (Nz, Ny, Nx) over the scanned field, dx, dz) of a PtyRAD v1 checkpoint."""
    import h5py
    with h5py.File(model, "r") as ck:
        dx = float(ck["model_attributes"]["dx"][()])
        dz = float(np.asarray(ck["optimizable_tensors"]["slice_thickness"][()]).ravel()[0])
        objp = np.asarray(ck["optimizable_tensors"]["objp"]).sum(0)
        npix = ck["optimizable_tensors"]["probe"].shape[-1]
        pos = np.asarray(ck["model_attributes"]["crop_pos"]) + npix // 2
    return objp[:, pos[:, 0].min() + margin:pos[:, 0].max() - margin,
                pos[:, 1].min() + margin:pos[:, 1].max() - margin], dx, dz


def depth_profile(obj):
    s = obj.reshape(len(obj), -1).astype(np.float64)
    s = s - s.mean(1, keepdims=True)
    others = s.sum(0)[None] - s
    g = (s * others).sum(1) / np.linalg.norm(others, axis=1)
    return g / g.max()


def fwhm(p, dz, level=0.5):
    """(top, bottom) depth where p crosses level on each side of its peak, in A; None where it never falls that far."""
    k = int(np.argmax(p))
    top = bot = None
    for i in range(k, 0, -1):
        if p[i - 1] < level <= p[i]:
            top = (i - 1 + (level - p[i - 1]) / (p[i] - p[i - 1]) + 0.5) * dz
            break
    for i in range(k, len(p) - 1):
        if p[i + 1] < level <= p[i]:
            bot = (i + (p[i] - level) / (p[i] - p[i + 1]) + 0.5) * dz
            break
    return top, bot


def edges(p, dz, n_iter=60):
    """(top, bottom) where p crosses half its median between the two, iterated from the FWHM; None as in fwhm."""
    z, level = (np.arange(len(p)) + 0.5) * dz, 0.5
    for _ in range(n_iter):
        t, b = fwhm(p, dz, level)
        new = 0.5 * np.median(p[(z >= (0 if t is None else t)) & (z <= (len(p) * dz if b is None else b))])
        if abs(new - level) < 1e-4:
            break
        level = 0.5 * (level + new)
    return t, b


def lattice_shifts(sl, dx, n_peaks=12, kmin=0.15, kmax=1.2):
    """Lateral shift (n, 2) [A, (row, col)] of each slice of sl against the middle one, from lattice phases.

    The strongest reflections g of the summed slices are found in a Hann-windowed FFT. A slice shifted by d has the
    phase -2 pi g.d at g, so d is the weighted least-squares solution over the reflections. Phases are unwrapped
    outward from the middle slice."""
    n, ny, nx = sl.shape
    win = np.outer(np.hanning(ny), np.hanning(nx))
    s = (sl - sl.mean((1, 2), keepdims=True)) * win
    N = 1024
    F = np.abs(np.fft.fftshift(np.fft.fft2(s.sum(0), s=(N, N))))
    k = (np.arange(N) - N // 2) / (N * dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    K = np.hypot(KY, KX)
    F[(K < kmin) | (K > min(kmax, 0.45 / dx)) | (KY < 0) | ((KY == 0) & (KX < 0))] = 0      # one of each Friedel pair
    r = int(np.ceil(3 * N / min(ny, nx)))                                                   # clear a peak's Hann lobe
    g = []
    for _ in range(n_peaks):
        i, j = np.unravel_index(np.argmax(F), F.shape)
        if F[i, j] <= 0:
            break
        g.append((KY[i, j], KX[i, j]))
        F[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = 0
    g = np.array(g)
    ey = np.exp(-2j * np.pi * np.outer(g[:, 0], np.arange(ny) * dx))
    ex = np.exp(-2j * np.pi * np.outer(g[:, 1], np.arange(nx) * dx))
    A = np.einsum("gy,zyx,gx->zg", ey, s, ex, optimize=True)                               # (slices, reflections)
    ref = n // 2
    ph = np.angle(A * A[ref].conj())
    ph = np.concatenate([np.unwrap(ph[ref::-1], axis=0)[::-1], np.unwrap(ph[ref:], axis=0)[1:]])
    w = np.abs(A) * np.abs(A[ref])
    out = np.empty((n, 2))
    for z in range(n):
        sw = np.sqrt(w[z])[:, None]
        out[z] = np.linalg.lstsq(sw * (-2 * np.pi * g), sw[:, 0] * ph[z], rcond=None)[0]
    return out


def readout(obj, dx, dz):
    from mep_reference import lean_tilt
    p = depth_profile(obj)
    top, bot = edges(p, dz)
    h0, h1 = fwhm(p, dz)
    box = len(p) * dz
    touches = [s for s, hit in (("top", top is None or top < MARGIN * dz),
                                ("bottom", bot is None or bot > box - MARGIN * dz)) if hit]
    t0, t1 = 0.0 if top is None else top, box if bot is None else bot
    z = (np.arange(len(p)) + 0.5) * dz
    h0, h1 = 0.0 if h0 is None else h0, box if h1 is None else h1
    inside = np.flatnonzero((z >= h0) & (z <= h1))
    disp = lattice_shifts(obj[inside], dx)
    lean = lean_tilt(z[inside], disp)
    h = len(inside) // 2
    parts = [lean_tilt(z[inside][q], disp[q])["tilt_mrad"] for q in (slice(None, h + 1), slice(h, None))]
    spread = [abs(parts[0][k] - parts[1][k]) / 2 for k in range(2)]      # 0 for a straight column, large for a bent one
    std = obj.reshape(len(obj), -1).std(1)
    above = np.flatnonzero(std >= 0.5 * std.max())
    return {"thickness_A": float(t1 - t0), "top_A": float(t0), "bottom_A": float(t1),
            "thickness_halfpeak_A": float(h1 - h0), "box_A": float(box),
            "contained": not touches, "touches": touches, "lean_mrad": lean["tilt_mrad"],
            "lean_lsq_mrad": lean["tilt_lsq_mrad"], "lean_spread_mrad": spread,
            "lean_top_bottom_mrad": parts, "profile": p.tolist(), "shift_A": disp.tolist(), "shift_z_A": z[inside].tolist(), "n_slices_inside": int(len(inside)),
            "thickness_std_fwhm_A": float((above[-1] - above[0] + 1) * dz)}
