"""Experimental integrated bright-field intensity of every session dataset, relative to the vacuum.

    I_BF(r) = sum of the PACBED within r mrad of the optic axis / vacuum counts (dose-interpolated, bott.experiment)

with the crop, centre and mrad/px of each dataset's own fit. Compared with the simulated curves of
scripts/synthetic/bf_thickness_curves.py (same definition, incident intensity = 1). Writes a JSON table.

    python scripts/analysis/session_bf_intensity.py --results R/session_20260909_r7 R/..._wide R/..._thick \
        --json bf_intensity.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "survey"))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def ibf(pattern, center, mrad_per_px, radii, norm):
    rr, cc = np.indices(pattern.shape)
    k = np.hypot(rr - center[0], cc - center[1]) * mrad_per_px
    return [float(pattern[k <= r].sum() / norm) for r in radii]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--radii", type=float, nargs="+", default=[20.0, 25.0, 28.0, 30.0, 32.0, 35.0])
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from session_followup import collect_passes, merge_rows
    from session_init_estimators import load
    out = []
    for r in merge_rows(collect_passes(a.results, a.trial)):
        e = load(Path(r["checkpoint"]).parent, a.trial)
        v = e.vacuum_counts
        row = {"name": r["name"], "thickness_A": r["thickness_A"], "tilt_mrad": [r["tilt_y_mrad"], r["tilt_x_mrad"]],
               "tilt_mag_mrad": float(np.hypot(r["tilt_y_mrad"], r["tilt_x_mrad"])), "loss": r["loss"],
               "radii_mrad": a.radii, "ibf": ibf(e.pattern, e.center_px, e.mrad_per_px, a.radii, v),
               "ibf_vacuum": ibf(e.vacuum, e.vacuum_center_px or e.center_px, e.mrad_per_px, a.radii,
                                 e.vacuum.sum()),
               "crop_total": float(e.pattern.sum() / v)}
        out.append(row)
        print(f"{r['name']} t {r['thickness_A']:6.1f} |tilt| {row['tilt_mag_mrad']:5.1f}  I_BF(28) {row['ibf'][2]:.3f}  "
              f"total in crop {row['crop_total']:.3f}", flush=True)
    json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
