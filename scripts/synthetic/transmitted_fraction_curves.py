"""Simulated transmitted fraction F(R, t): intensity within R of the optic axis / incident probe, frozen phonons.

The counterpart of scripts/analysis/transmitted_fraction.py. A thicker crystal sends more electrons (mostly TDS)
beyond the detector edge, so F(R_edge, t) falls with t; electrons the simulation's anti-aliasing aperture removes
never come back, so its cutoff (--max-angle, set by --sampling: 2/3 of Nyquist) must lie well beyond the largest R.

One multislice per (tilt, configuration) gives the whole thickness curve (exact cupy engine, position-averaged over
one unit cell; scripts/synthetic/bf_thickness_curves.simulate). Tilts in the detector frame.

    python scripts/synthetic/transmitted_fraction_curves.py --tilt 10.21 3.03 --theta 94.14 --t-max 2000 \
        --configs 0 1 2 3 --sigma 0.076 --sampling 0.05 --max-angle 125 --out 1901_thick.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/synthetic"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, nargs=2, action="append", required=True, metavar=("TY", "TX"),
                    help="detector-frame tilt (mrad); repeat for several tilts")
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--t-max", type=float, default=2000.0)
    ap.add_argument("--configs", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--sigma", type=float, default=0.076, help="u_rms per axis (A); Si at room temperature")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sampling", type=float, default=0.05)
    ap.add_argument("--max-angle", type=float, default=125.0)
    ap.add_argument("--extent", type=float, default=76.0)
    ap.add_argument("--radii", type=float, nargs="+", default=[30.0, 40.0, 50.0, 60.0, 62.5])
    ap.add_argument("--det-mrad", type=float, default=0.9983, help="detector mrad/px of the square 128 x 128 detector")
    ap.add_argument("--det-center", type=float, nargs=2, default=[62.7, 63.5], help="optic axis on it (row, col) px")
    ap.add_argument("--every", type=int, default=4, help="exit plane every n slices (memory: planes x canvas)")
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bf_thickness_curves import simulate
    t0 = time.time()
    r = simulate(a.cif, [tuple(t) for t in a.tilt], a.theta, a.radii, configs=a.configs, sigma_A=a.sigma,
                 seed=a.seed, t_max=a.t_max, sampling=a.sampling, extent=a.extent, max_angle=a.max_angle,
                 pattern_every=1, every_n_slices=a.every, det_mrad_per_px=a.det_mrad,
                 det_center=tuple(a.det_center))
    inc = r["total"][:, :, :1]                                     # plane 0: the incident probe, all of it
    F = (r["ibf"] / inc[..., None]).mean(0)                        # (tilts, planes, radii), averaged over configs
    F_cfg = r["ibf"] / inc[..., None]
    square = r["patterns"].sum((-2, -1), dtype=np.float64) / inc[0]   # whole square detector, corners included
    np.savez_compressed(a.out, square=square, F=F, F_configs=F_cfg, thickness_A=r["thickness_A"], radii_mrad=r["radii_mrad"],
                        tilts_det=r["tilts_det"], total=(r["total"] / inc).mean(0),
                        meta=json.dumps(vars(a) | {"seconds": time.time() - t0}))
    t = r["thickness_A"]
    for j, tl in enumerate(a.tilt):
        print(f"tilt {tl}: " + "  ".join(f"t {t[i]:.0f}: F(edge) {F[j, i, -1]:.4f}"
                                         for i in np.searchsorted(t, [0, 250, 500, 750, 1000, 1500, 2000])
                                         if i < len(t)))
    print(f"-> {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
