"""Measured transmitted fraction F(R): the pattern's counts within R of its disk centre over the incident counts.

F(R) = sum_{|k| <= R} pattern / (vacuum counts x dose_scale), the experimental counterpart of the simulated
"intensity within R / incident probe" (scripts/synthetic/transmitted_fraction_curves.py). dose_scale is the
probe-current drift between the pattern and the shape vacuum from the time-interpolated vacuum references
(bott.experiment._dose_scale). A thicker crystal sends more electrons (mostly TDS) beyond R, so F(R) falls with t.

Background: the vacuum's mean count per pixel beyond --bg-mrad (no beam there) is subtracted per pixel from both
the pattern and the vacuum sums; F is reported with and without it.

    python scripts/analysis/transmitted_fraction.py --configs ~/scratch/bott-bench/r9/thick/configs/*.yaml \
        --radii 30 40 50 60 --json fractions.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def disk_sum(img, center, mrad_per_px, r_mrad):
    y, x = np.indices(img.shape)
    m = np.hypot(y - center[0], x - center[1]) * mrad_per_px <= r_mrad
    return float(img[m].sum()), int(m.sum())


def measure(path, radii, bg_mrad):
    from bott.config import load_config
    from bott.experiment import FLIPS, bf_disk_edge, load_experiment, load_pattern, remove_dead_pixels
    cfg = load_config(path)
    e = load_experiment(cfg)
    ex, pp = cfg["experiment"], cfg["experiment"]["preprocess"]
    vac = np.ascontiguousarray(FLIPS[pp["flip"]](load_pattern(ex["vacuum"])))
    if pp["dead_pixels"]["method"] == "median":
        vac = remove_dead_pixels(vac, pp["dead_pixels"]["threshold"])[0]
    vc = bf_disk_edge(vac)[1]
    pat, pc, mpp = e.full_pattern, e.full_center_px, e.mrad_per_px
    yv, xv = np.indices(vac.shape)
    far = np.hypot(yv - vc[0], xv - vc[1]) * mpp > bg_mrad
    bg = float(vac[far].mean())
    edge_px = min(pc[0], pc[1], pat.shape[0] - 1 - pc[0], pat.shape[1] - 1 - pc[1])
    r_edge = edge_px * mpp
    vac_tot = float(vac.sum())
    inc_raw = vac_tot * e.dose_scale
    inc_bg = (vac_tot - bg * vac.size) * e.dose_scale
    out = {"shape": list(pat.shape), "mrad_per_px": mpp, "center_px": list(pc), "r_edge_mrad": r_edge,
           "dose_scale": e.dose_scale, "bg_per_px": bg, "vac_in_40_over_total": disk_sum(vac, vc, mpp, 40.0)[0] / vac_tot,
           "F": {}, "F_raw": {}}
    for r in list(radii) + ["edge"]:
        R = r_edge - mpp if r == "edge" else float(r)
        if R > r_edge:
            continue
        s, n = disk_sum(pat, pc, mpp, R)
        key = "edge" if r == "edge" else f"{R:g}"
        out["F_raw"][key] = s / inc_raw
        out["F"][key] = (s - bg * n) / inc_bg
        if r == "edge":
            out["R_edge_used_mrad"] = R
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--radii", type=float, nargs="+", default=[30.0, 40.0, 50.0, 60.0])
    ap.add_argument("--bg-mrad", type=float, default=45.0)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = {}
    for p in a.configs:
        n = Path(p).stem
        r = measure(p, a.radii, a.bg_mrad)
        res[n] = r
        print(n, f"edge {r['r_edge_mrad']:.1f} mrad, dose {r['dose_scale']:.4f}, bg {r['bg_per_px']:.4g}/px, "
              f"vac<40 {r['vac_in_40_over_total']:.4f} |", "  ".join(f"F({k}) {v:.4f}" for k, v in r["F"].items()),
              flush=True)
    Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
