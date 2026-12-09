"""Pack the round-8 I_BF(t) curves into the table bott.initial_guess reads (thickness from the integrated BF intensity).

Input: the npz files of scripts/synthetic/bf_thickness_curves.py (frozen phonons split over several files, and the static run).
Output (float32): direction-A tilt magnitudes, thickness, radii, and I_BF / I_incident averaged over all phonon
configurations (and the static curve for reference), plus the generating metadata.

    python scripts/synthetic/make_ibf_table.py --phonons ph_0-9.npz ph_10-19.npz --static static.npz \
        --out data/si/ibf_curves_si110_300kV_30mrad.npz
"""
import argparse
import json

import numpy as np


def rel_curves(files):
    ibf, n = [], 0
    for f in files:
        d = np.load(f)
        ibf.append(d["ibf"])                                       # (configs, tilts, planes, radii)
        n += int(d["n_configs"]) if d["n_configs"].ndim == 0 else len(d["configs"])
        t, radii, meta = d["thickness_A"], d["radii_mrad"], json.loads(str(d["meta"]))
    ibf = np.concatenate(ibf, 0)
    rel = ibf / ibf[:, :, :1, :]                                   # plane 0 = the incident probe
    return rel.mean(0), t, radii, meta, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phonons", nargs="+", required=True)
    ap.add_argument("--static", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ph, t, radii, meta, n = rel_curves(a.phonons)
    st, *_ = rel_curves([a.static])
    sel = [i for i, row in enumerate(meta["tilts"]) if row[0] == "A"]
    mags = np.array([meta["tilts"][i][1] for i in sel])
    np.savez_compressed(a.out, tilt_mag_mrad=mags.astype(np.float32), thickness_A=t.astype(np.float32),
                        radii_mrad=radii.astype(np.float32), ibf_phonon=ph[sel].astype(np.float32),
                        ibf_static=st[sel].astype(np.float32),
                        meta=json.dumps({**meta, "n_phonon_configs": n, "direction": "A",
                                         "definition": "sum within r of the optic axis / incident probe sum",
                                         "source": [str(f) for f in a.phonons + [a.static]]}))
    print(a.out, ph[sel].shape, "configs", n)


if __name__ == "__main__":
    main()
