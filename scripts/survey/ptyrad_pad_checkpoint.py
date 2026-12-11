"""Add empty slices above the object of a PtyRAD v1 checkpoint, and move the probe back by the same depth (round 10).

For a crystal that touches the top of its box (1820, 1822). PtyRAD's obj_z_recenter cannot do it: at every percentile it
moves these two by less than 0.07 slices per iteration (and up, not down, above 95), and it moves the probe back without
the tilt, which displaces it sideways by depth x tan(tilt). The TILTED propagator here leaves every pattern unchanged.

    python scripts/survey/ptyrad_pad_checkpoint.py model_iter0200.hdf5 out.hdf5 --slices 10
"""
import argparse
import shutil

import numpy as np


def propagator(n, dx, dz, lam, tilt_mrad):
    """PtyRAD's propagator: kz plus the lateral shift of the tilt (y, x)."""
    k = np.fft.fftfreq(n, dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    ty, tx = np.tan(np.asarray(tilt_mrad, float) * 1e-3)
    return np.exp(2j * np.pi * dz * (np.sqrt(1 / lam ** 2 - KY ** 2 - KX ** 2) + KY * ty + KX * tx))


def shift_probe(probe, depth_A, dx, lam, tilt_mrad):
    return np.fft.ifft2(np.fft.fft2(probe) * propagator(probe.shape[-1], dx, -depth_A, lam, tilt_mrad))


def pad(model, out, slices):
    import h5py
    shutil.copyfile(model, out)
    with h5py.File(out, "r+") as ck:
        t, m = ck["optimizable_tensors"], ck["model_attributes"]
        dz, dx, lam = float(t["slice_thickness"][()]), float(m["dx"][()]), float(m["lambd"][()])
        tilt = t["obj_tilts"][0]
        for k, empty in (("obja", 1.0), ("objp", 0.0)):
            o = t[k][()]
            top = np.full((o.shape[0], slices) + o.shape[2:], empty, o.dtype)
            del t[k]
            t[k] = np.concatenate([top, o], axis=1)
        p = t["probe"][()]
        t["probe"][...] = shift_probe(p, slices * dz, dx, lam, tilt).astype(p.dtype)
    print(f"{out}: {slices} empty slices on top, probe back {slices * dz:.0f} A at tilt {np.round(tilt, 2).tolist()} mrad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--slices", type=int, required=True)
    a = ap.parse_args()
    pad(a.model, a.out, a.slices)


if __name__ == "__main__":
    main()
