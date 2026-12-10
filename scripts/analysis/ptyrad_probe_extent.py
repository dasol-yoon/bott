"""Lateral extent of a PtyRAD probe at the bottom object slice, against the simulation window (simu_Npix * dx).

User rule (2026-12-10): above 70 % of the window, run with a larger simu_Npix.

The probe spreads with depth, and PtyRAD's tilted propagator also moves it sideways: each slice multiplies the wave by
exp(i dz (Ky tan ty + Kx tan tx)), so over the box the probe walks depth * tan(tilt) away from the window centre (17 A
for 33.7 mrad over 49 nm). What leaves the window wraps round to the wrong part of the object. Two numbers, both at 90 %
of the intensity, both in vacuum (no scattering by the object):
    size      diameter of the disk about the probe's own centre
    centred   diameter of the disk about the window centre, i.e. size plus walk: what the window must hold

A reconstructed probe is a compact beam plus a background that fills the window and grows with the iterations (0.2-0.3 of
the power after 200), with ghosts of the beam every 128 px: PtyRAD v1 matches a 384 px simulated pattern to the 128 px
detector by bilinear interpolation without antialiasing, i.e. the centre pixel of every 3 x 3, and leaves the rest of the
probe's k-space weakly constrained. A larger window would only be filled in turn, so the rule is applied to the beam:
what lies within half the 128 px period of the beam's centre where it is in focus.

    python scripts/analysis/ptyrad_probe_extent.py --root RUNS_DIR     # reconstructed probes of every run
"""
import argparse
import glob
from pathlib import Path

import numpy as np

FRAC, MAX_FILL = 0.9, 0.7
GRID = 1024


def probe(ab, conv_mrad, lam, dx, n=GRID):
    """Entrance probe (n, n), centred, from Krivanek cartesian aberrations (A): C10, C12a/b, C21a/b, C23a/b."""
    k = np.fft.fftfreq(n, dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    a, p = np.hypot(KY, KX) * lam, np.arctan2(KY, KX)
    chi = ab.get("C10", 0.0) * a ** 2 / 2
    for key, o, m in (("C12", 1, 2), ("C21", 2, 1), ("C23", 2, 3)):
        chi = chi + a ** (o + 1) / (o + 1) * (ab.get(key + "a", 0.0) * np.cos(m * p) + ab.get(key + "b", 0.0) * np.sin(m * p))
    return np.fft.fftshift(np.fft.ifft2((a <= conv_mrad * 1e-3) * np.exp(-2j * np.pi / lam * chi)))


def _disk(I, r, frac):
    o = np.argsort(r, axis=None)
    c = np.cumsum(I.ravel()[o])
    return float(2 * r.ravel()[o][np.searchsorted(c, frac * c[-1])])


def extent(pr, dx, lam, depth_A, tilt_mrad=(0.0, 0.0), n=GRID, frac=FRAC):
    """Size, walk and centred extent (A) after depth_A of tilted propagation. pr: (ny, nx) or (modes, ny, nx)."""
    pr = np.atleast_3d(pr) if pr.ndim == 3 else pr[None]
    m = pr.shape[-1]
    if m < n:
        lo = n // 2 - m // 2
        pad = np.zeros((len(pr), n, n), complex)
        pad[:, lo:lo + m, lo:lo + m] = pr
        pr = pad
    k = np.fft.fftfreq(pr.shape[-1], dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    ty, tx = np.tan(np.asarray(tilt_mrad, float) * 1e-3)
    H = np.exp(2j * np.pi * depth_A * (np.sqrt(1 / lam ** 2 - KY ** 2 - KX ** 2) + KY * ty + KX * tx))
    I = sum(np.abs(np.fft.ifft2(np.fft.fft2(q) * H)) ** 2 for q in pr)
    x = (np.arange(pr.shape[-1]) - pr.shape[-1] // 2) * dx
    Y, X = np.meshgrid(x, x, indexing="ij")
    cy, cx = float((I * Y).sum() / I.sum()), float((I * X).sum() / I.sum())
    return {"size_A": _disk(I, np.hypot(Y - cy, X - cx), frac), "centred_A": _disk(I, np.hypot(Y, X), frac),
            "centre_A": [cy, cx], "I": I}


def core(pr, dx, lam, radius_A=9.6, depth_A=500.0):
    """(beam without the background that fills the window, share of the power removed). pr: (modes, n, n) at the entrance."""
    n = pr.shape[-1]
    k = np.fft.fftfreq(n, dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    step = np.exp(2j * np.pi * np.sqrt(1 / lam ** 2 - KY ** 2 - KX ** 2))
    F = np.fft.fft2(pr)
    z = max(np.arange(0.0, depth_A + 1, 10.0), key=lambda z: (np.abs(np.fft.ifft2(F[0] * step ** z)) ** 4).sum())
    q = np.fft.ifft2(F * step ** z)
    I = (np.abs(q) ** 2).sum(0)
    cy, cx = np.unravel_index(I.argmax(), I.shape)
    i = np.arange(n)
    keep = np.hypot(*np.meshgrid(i - cy, i - cx, indexing="ij")) * dx < radius_A
    return np.fft.ifft2(np.fft.fft2(q * keep) * step ** -z), float((I * ~keep).sum() / I.sum())


def inside(e, win_A, dx):
    """Fraction of the intensity inside a win_A square about the window centre."""
    I = e["I"]
    h, c = int(round(win_A / dx / 2)), I.shape[-1] // 2
    return float(I[c - h:c + h, c - h:c + h].sum() / I.sum())


def window_px(extent_A, dx, fill=MAX_FILL, step=64, least=128):
    return max(least, int(step * np.ceil(extent_A / fill / dx / step)))


def track(model, lam=0.019687489):
    """Extent of a checkpoint's reconstructed probe at its bottom slice."""
    import h5py
    with h5py.File(model, "r") as ck:
        t, m = ck["optimizable_tensors"], ck["model_attributes"]
        dx = float(m["dx"][()])
        dz = float(np.asarray(t["slice_thickness"][()]).ravel()[0])
        nz = t["objp"].shape[1]
        p = np.asarray(t["probe"])
        p = p[..., 0] + 1j * p[..., 1] if p.shape[-1] == 2 and not np.iscomplexobj(p) else p
        tilt = np.asarray(t["obj_tilts"])[0]
    p, background = core(p, dx, lam, depth_A=nz * dz)
    e = extent(p, dx, lam, (nz - 1) * dz, tilt)
    win = p.shape[-1] * dx
    return {"size_A": e["size_A"], "centred_A": e["centred_A"], "centre_A": e["centre_A"], "window_px": p.shape[-1],
            "window_A": win, "size_fill": e["size_A"] / win, "centred_fill": e["centred_A"] / win,
            "inside": inside(e, win, dx), "background": background,
            "needed_px": window_px(e["centred_A"], dx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="one directory per run")
    a = ap.parse_args()
    for d in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        found = sorted(glob.glob(f"{d}/*/model_iter*.hdf5"))
        if not found:
            continue
        t = track(found[-1])
        print(f"{d.name} iter {found[-1][-9:-5]}: size {t['size_A']:.1f} A ({100 * t['size_fill']:.0f} %), with walk "
              f"{t['centred_A']:.1f} A ({100 * t['centred_fill']:.0f} % of {t['window_px']} px), {100 * t['inside']:.0f} % "
              f"of the beam inside, background {100 * t['background']:.0f} %" + ("" if t["centred_fill"] <= MAX_FILL else f"  -> {t['needed_px']} px"), flush=True)


if __name__ == "__main__":
    main()
