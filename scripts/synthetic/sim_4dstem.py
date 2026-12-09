"""Simulated 4D-STEM of a tilted crystal with a known probe defocus, as an HDF5 that the tcBF/acBF fit reads.

Purpose: does the tcBF defocus fit (fast-acbf, ptyrad_work preparation/acbf.py) return the true C10 when the crystal
is tilted? The probe is defined at the entrance surface of the specimen (abTEM multislice starts there), with
C10 = ``--c10`` (Kirkland / abTEM / PtyRAD convention, C10 = -defocus). The fit reports a mid-plane C10; with the
object box equal to the specimen thickness its entrance value is C10_mid - t / 2 (aberrations_ptyrad).

Scan and detector frames are aligned and the crystal is not rotated in plane (theta = 0); the tilt is applied to
the crystal. Each position is detected separately (exact cupy engine, full canvas) and resampled to the experimental
detector (128 x 128 px, 1.0224 mrad/px). Layout and metadata follow the Andromeda / py4DSTEM files of the session
(datacube_root/datacube/data [scan_y, scan_x, det_y, det_x], calibration, SoM2k), and the file name carries _df10 so
the fit's nominal C10 and search range are those of the real data.

    python scripts/synthetic/sim_4dstem.py --out sim_t250_ty10.hdf5 --thickness 250 --tilt 10 0 --c10 50
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def simulate(cif, thickness, tilt_yx, c10, n_scan=64, step=0.5002768623205391, sampling=0.1, extent=76.0,
             det_shape=(128, 128), mrad_per_px=1.022363359270623, device="gpu", log=print):
    from bott.config import DEFAULTS, deep_merge
    from bott.conventions import abtem_to_yx
    from bott.detector import Detector
    from bott.simulation import Simulator
    max_angle = 45.0                      # the fit uses the BF disk (30 mrad) only; the detector beyond is left empty
    cfg = deep_merge(DEFAULTS, {
        "specimen": {"cif": str(cif), "extent_A": [extent, extent]},
        "simulation": {"energy_eV": 300e3, "semiangle_mrad": 30.0, "defocus_A": 0.0, "aberrations": {"C10": float(c10)},
                       "lateral_sampling_A": sampling, "grid": "commensurate",
                       "thickness": {"max_A": float(thickness), "every_n_slices": 1}, "device": device,
                       "engine": "cupy"}})
    sim = Simulator(cfg, max_angle)
    eng = sim.fast_engine()
    xp = eng.xp
    T = eng.transmissions(0, sim._first_potential())
    n = sim.n_slices_for(thickness)
    pk, w, prop, _, dz = eng.probe(*tilt_yx)
    det = Detector(det_shape, mrad_per_px, ((det_shape[0] - 1) / 2, (det_shape[1] - 1) / 2), oversample=4)
    ext = np.asarray(eng.canvas) * np.asarray(eng.sampling)
    iy, ix = np.meshgrid(np.arange(n_scan), np.arange(n_scan), indexing="ij")
    pos = np.stack([ext[0] / 4 + ix.ravel() * step, ext[1] / 4 + iy.ravel() * step], 1)    # abTEM (x, y)
    out = np.empty((n_scan * n_scan,) + tuple(det_shape), np.float32)
    t0 = time.time()
    for a in range(0, len(pos), eng.batch):
        psi, _ = eng._initial(pk, pos[a:a + eng.batch])
        for s in range(n):
            psi_k = xp.fft.fft2(psi * T[s]) * prop
            if s < n - 1:
                psi = xp.fft.ifft2(psi_k)
        sub = psi_k[..., eng.crop_ix[:, None], eng.crop_iy[None, :]]
        I = ((sub.real ** 2 + sub.imag ** 2) * w[None, :, None, None]).sum(1)
        P = det.resample(abtem_to_yx(I), eng.angular_sampling[::-1], 0.0)
        out[a:a + len(P)] = (P.get() if hasattr(P, "get") else P).astype(np.float32)
    log(f"t {thickness} A ({n} slices of {dz:.3f} A), tilt {tilt_yx} mrad, C10 {c10} A: "
        f"{len(pos)} positions in {time.time() - t0:.0f} s", flush=True)
    return out.reshape(n_scan, n_scan, *det_shape), float(n * dz)


def write_h5(path, data, step, mrad_per_px, kv=300.0, conv=30.0):
    import h5py
    with h5py.File(path, "w") as f:
        f["datacube_root/datacube/data"] = data
        c = f.create_group("datacube_root/metadatabundle/calibration")
        c["QR_flip"] = False
        c["Q_pixel_size"] = mrad_per_px
        c["Q_pixel_units"] = b"mrad"
        c["R_pixel_size"] = step
        c["R_pixel_units"] = b"A"
        c["convergence_semiangle_mrad"] = conv
        s = f.create_group("datacube_root/datacube/metadatabundle/SoM2k")
        s["high tension"] = kv * 1e3
        s["scan rotation"] = 0.0
        s["camera length"] = 0.297898


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="must contain _df<N> for the fit's nominal C10")
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--thickness", type=float, required=True)
    ap.add_argument("--tilt", type=float, nargs=2, default=[0.0, 0.0], help="crystal tilt (tilt_y, tilt_x) mrad")
    ap.add_argument("--c10", type=float, required=True, help="entrance-plane C10 [A]")
    ap.add_argument("--n-scan", type=int, default=64)
    a = ap.parse_args()
    step, mpp = 0.5002768623205391, 1.022363359270623
    data, t = simulate(a.cif, a.thickness, a.tilt, a.c10, n_scan=a.n_scan, step=step, mrad_per_px=mpp)
    write_h5(a.out, data, step, mpp)
    print(f"-> {a.out} (thickness {t:.1f} A)")


if __name__ == "__main__":
    main()
