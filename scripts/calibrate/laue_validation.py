"""Validate the Laue-arc tilt estimate (bott/laue.py) on simulated PACBEDs of known tilt, Si 1758 geometry.

Simulates the profile stack (cupy engine, detector blur and in-plane rotation of the Si 1758 config) for tilts of
magnitude 0-15 mrad in 8 directions, reads planes at several thicknesses, runs both estimators and stores the
zone-axis positions, so the sign/frame (c = SIGN * tilt) and the accuracy can be read off.

    python scripts/calibrate/laue_validation.py --out ~/scratch/bott-bench/laue_validation.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/bott-bench/laue_validation.json"))
    ap.add_argument("--mags", type=float, nargs="+", default=[0, 2, 4, 6, 9, 12, 15])
    ap.add_argument("--ndir", type=int, default=8)
    ap.add_argument("--thick", type=float, nargs="+", default=[150, 220, 350, 500])
    ap.add_argument("--theta", type=float, default=94.21)
    ap.add_argument("--methods", nargs="+", default=["laue", "symmetry"])
    ap.add_argument("--save-patterns", help="npz path for the simulated patterns")
    ap.add_argument("--set", nargs="*", default=[], help="extra config overrides, e.g. specimen.frozen_phonons.enabled=true")
    a = ap.parse_args()
    from bott.config import load_config
    from bott.laue import significance, zone_axis_position
    from bott.pipeline import Problem
    tmax = max(a.thick) + 10
    cfg = load_config(REPO / "configs/si_1758.yaml", ["simulation.engine=cupy", f"simulation.thickness.max_A={tmax}",
                                                      f"bo.params.thickness_A=[20,{tmax}]"] + a.set)
    pr = Problem(cfg)
    info = pr.exp.info if hasattr(pr.exp, "info") else {}
    center = np.asarray(pr.fm.det.center, float)
    mpp = float(pr.fm.det.s)
    R = float(cfg["calibration"]["convergence_angle_mrad"]) / mpp
    rows, pats = [], {}
    dirs = (np.arange(a.ndir) * 360.0 / a.ndir + 10.0) % 360
    for m in a.mags:
        for d in (dirs if m > 0 else [0.0]):
            ty, tx = m * np.sin(np.deg2rad(d)), m * np.cos(np.deg2rad(d))
            P, t = pr.fm.stack(ty, tx, a.theta, t_stop=tmax)
            for tt in a.thick:
                i = int(np.argmin(abs(t - tt)))
                img = P[i]
                row = dict(tilt_y=ty, tilt_x=tx, mag=m, dir=float(d), t=float(t[i]))
                for meth in a.methods:
                    t0 = time.time()
                    c, inf = zone_axis_position(img, center, R, method=meth, mrad_per_px=mpp)
                    row[meth] = (c * mpp).tolist()
                    row[meth + "_score"] = inf["best"]
                    row[meth + "_z"], row[meth + "_edge"], row[meth + "_prom"] = significance(inf["score"])
                    row[meth + "_s"] = round(time.time() - t0, 3)
                rows.append(row)
                if a.save_patterns:
                    pats[f"{ty:.3f}_{tx:.3f}_{tt:.0f}"] = img.astype(np.float32)
            print(f"tilt ({ty:+6.2f}, {tx:+6.2f})  " + "  ".join(f"{m} c {np.round(rows[-1][m], 2)} z {rows[-1][m + '_z']:.1f}"
                                                              for m in a.methods), flush=True)
    meta = dict(center=center.tolist(), mrad_per_px=mpp, bf_radius_px=R, theta=a.theta)
    Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    if a.save_patterns:
        np.savez_compressed(a.save_patterns, **pats)
    # summary: best sign per method and the error with it
    for meth in a.methods:
        T = np.array([[r["tilt_y"], r["tilt_x"]] for r in rows])
        C = np.array([r[meth] for r in rows])
        for s in (-1, 1):
            e = np.hypot(*(C - s * T).T)
            print(f"{meth:8s} c = {s:+d} * tilt: median error {np.median(e):5.2f} mrad, 90th pct {np.percentile(e, 90):5.2f},"
                  f" within 2 mrad {np.mean(e < 2):.0%}")


if __name__ == "__main__":
    main()
