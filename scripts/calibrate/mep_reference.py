"""Tilt, in-plane rotation and thickness of a crystal from a PtyRAD multislice (MEP) reconstruction.

    python scripts/calibrate/mep_reference.py MODEL.hdf5 [--truth truth.json] [--fig out.png]

* tilt (PtyRAD object-tilt convention, mrad): lateral displacement of each slice relative to the middle one
  (sub-pixel phase correlation), fitted linearly against depth: tilt = arctan(d displacement / dz). The slope is a
  Theil-Sen (median of pairwise slopes) fit: the outermost, low-signal surface slices of real-data reconstructions
  can jump by ~0.35 A in the registration and would dominate a least-squares fit (also reported, as *_lsq_mrad).
  On a reconstruction run with a fixed object tilt this is the *residual* lean; it is compressed (about 1/7 of the
  tilt error in the BOTT 4D round trip, about 0.12-0.3 per mrad on Si 1758) but has the right sign, so the tilt at
  which it crosses zero is the useful number.
* theta (deg, CCW as displayed from +col, mod 180): direction of the Si 004 reflection (parallel to [001], the
  +col axis of the upright BOTT cell) in the zero-padded FFT of the depth-summed phase. Lattice spacings in the
  reconstruction may be off by a scale factor (scan-step calibration), so the ring search allows +-8 %.
* thickness (A): full width at half maximum of the per-slice phase standard deviation.

This is the method behind the Si 1758 reference (theta ~ 93.2 deg, t ~ 228 A; the lean (-0.1, +2.4) mrad quoted for the
original zero-tilt MEP run was a least-squares fit, see above) and the
PtyRAD round trip of BOTT's own 4D simulation (scripts/synthetic/make_bott_4d.py).
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import theilslopes
from skimage.registration import phase_cross_correlation


def lean_tilt(z, disp_A):
    """Tilt (mrad) from per-slice lateral displacement disp_A (n, 2) [A, (row, col)] against depth z (n,) [A]."""
    z = np.asarray(z, float)
    d = np.asarray(disp_A, float)
    ts = [float(np.arctan(theilslopes(d[:, k], z)[0]) * 1e3) for k in range(2)]
    ls = [float(np.arctan(np.polyfit(z, d[:, k], 1)[0]) * 1e3) for k in range(2)]
    return {"tilt_mrad": ts, "tilt_lsq_mrad": ls}


def analyse(model, d004=5.431 / 4, margin=10):
    with h5py.File(model, "r") as ck:
        dx = float(ck["model_attributes"]["dx"][()])
        dz = float(np.asarray(ck["optimizable_tensors"]["slice_thickness"][()]).ravel()[0])
        objp = np.asarray(ck["optimizable_tensors"]["objp"]).sum(0)            # (Nz, Ny, Nx)
        npix = ck["optimizable_tensors"]["probe"].shape[-1]
        pos = np.asarray(ck["model_attributes"]["crop_pos"]) + npix // 2
    r0, r1 = pos[:, 0].min() + margin, pos[:, 0].max() - margin
    c0, c1 = pos[:, 1].min() + margin, pos[:, 1].max() - margin
    crop = objp[:, r0:r1, c0:c1]
    std = crop.reshape(len(crop), -1).std(1)
    good = std > 0.5 * std.max()
    ref = int(np.flatnonzero(good)[len(np.flatnonzero(good)) // 2])
    disp = np.array([-phase_cross_correlation(crop[ref], crop[k], upsample_factor=50)[0] for k in range(len(crop))])
    z = (np.arange(len(crop)) - ref) * dz
    lt = lean_tilt(z[good], disp[good] * dx)
    tilt = lt["tilt_mrad"]
    zs = crop[good].sum(0)
    zs = zs - zs.mean()
    n = 2048
    win = np.outer(np.hanning(zs.shape[0]), np.hanning(zs.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(zs * win, s=(n, n)))) ** 2
    k = (np.arange(n) - n // 2) / (n * dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    K = np.hypot(KY, KX)
    ring = (K > 0.92 / d004) & (K < 1.08 / d004)
    Fr = np.where(ring, F, 0)
    peaks = []
    for _ in range(2):                                     # 004 and 00-4
        i = np.unravel_index(np.argmax(Fr), F.shape)
        sl = (slice(i[0] - 6, i[0] + 7), slice(i[1] - 6, i[1] + 7))
        w = F[sl]
        cy, cx = (KY[sl] * w).sum() / w.sum(), (KX[sl] * w).sum() / w.sum()
        peaks.append((np.degrees(np.arctan2(-cy, cx)) % 180, 1 / np.hypot(cy, cx)))
        Fr[i[0] - 20:i[0] + 21, i[1] - 20:i[1] + 21] = 0
    a = np.array([p[0] for p in peaks])
    theta = float(np.degrees(np.angle(np.mean(np.exp(2j * np.deg2rad(a))))) / 2 % 180)   # mean mod 180
    half = std >= 0.5 * std.max()
    idx = np.flatnonzero(half)
    fwhm = float((idx[-1] - idx[0] + 1) * dz)
    return {"tilt_y_mrad": tilt[0], "tilt_x_mrad": tilt[1],
            "tilt_y_lsq_mrad": lt["tilt_lsq_mrad"][0], "tilt_x_lsq_mrad": lt["tilt_lsq_mrad"][1],
            "inplane_rotation_deg": theta, "thickness_fwhm_A": fwhm,
            "d004_measured_A": float(np.mean([p[1] for p in peaks])), "dx_A": dx, "dz_A": dz,
            "slices_used": np.flatnonzero(good).tolist()}, {"disp": disp, "z": z, "std": std, "zsum": zs, "good": good}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--truth")
    ap.add_argument("--fig")
    a = ap.parse_args()
    res, extra = analyse(a.model)
    print(json.dumps(res, indent=2))
    if a.truth:
        t = json.loads(Path(a.truth).read_text())
        for k in ("tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg"):
            print(f"{k:22s} input {t[k]:+8.3f}   recovered {res[k]:+8.3f}   diff {res[k] - t[k]:+.3f}")
        print(f"{'thickness_A':22s} input {t['thickness_A']:8.1f}   FWHM {res['thickness_fwhm_A']:8.1f}")
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        ax[0].imshow(extra["zsum"], cmap="gray")
        ax[0].set_title(f"depth-summed phase; 004 at {res['inplane_rotation_deg']:.2f} deg")
        g = extra["good"]
        ax[1].plot(extra["z"][g], extra["disp"][g, 0] * res["dx_A"], "o-", label="row (y) displacement")
        ax[1].plot(extra["z"][g], extra["disp"][g, 1] * res["dx_A"], "s-", label="col (x) displacement")
        ax[1].set_xlabel("z rel. reference slice (A)"); ax[1].set_ylabel("A"); ax[1].legend()
        ax[1].set_title(f"tilt ({res['tilt_y_mrad']:+.2f}, {res['tilt_x_mrad']:+.2f}) mrad")
        ax[2].plot(np.arange(len(extra["std"])) * res["dz_A"], extra["std"], "o-")
        ax[2].set_xlabel("depth (A)"); ax[2].set_title(f"phase std per slice, FWHM {res['thickness_fwhm_A']:.0f} A")
        fig.savefig(a.fig, dpi=120)


if __name__ == "__main__":
    main()
