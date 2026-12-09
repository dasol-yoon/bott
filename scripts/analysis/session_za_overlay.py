"""Where is the zone axis on the PACBED? BOTT tilt and 2-fold estimate over the (sim - exp) difference map.

For every dataset of a session survey (the pass with the lowest loss), the difference (sim - exp) / max(exp) of the
BOTT fit on the cropped detector grid, with

    - the zone-axis position of the BOTT tilt:   c = centre + SIGN * (tilt_y, tilt_x) / mrad_per_px   (bott.laue)
    - the 2-fold symmetry estimate of round 7 (zone_axis.json; filled = passed the gate)
    - the "red spot": the maximum of the smoothed difference inside the BF disk (sim brighter than experiment)

and a summary of the distances between them against the tilt magnitude. Writes a JSON table next to the figure.

    python scripts/analysis/session_za_overlay.py --results R/session_20260909_r7 R/..._wide R/..._thick \
        --zone-axis zone_axis.json --out za_overlay.png --json za_overlay.json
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


def red_spot(diff, center, r_disk_px, sigma=1.5, margin_px=3.0):
    """(row, col) of the maximum of the smoothed difference inside the BF disk, its height and z-score there."""
    from scipy.ndimage import gaussian_filter
    d = gaussian_filter(diff, sigma)
    rr, cc = np.indices(d.shape)
    inside = np.hypot(rr - center[0], cc - center[1]) <= r_disk_px - margin_px
    v = np.where(inside, d, -np.inf)
    i, j = np.unravel_index(np.argmax(v), v.shape)
    z = (d[i, j] - np.median(d[inside])) / (1.4826 * np.median(np.abs(d[inside] - np.median(d[inside]))) + 1e-12)
    return (float(i), float(j)), float(d[i, j]), float(z)


def za_px(tilt_mrad, center, mrad_per_px):
    from bott.laue import SIGN
    return (center[0] + SIGN * tilt_mrad[0] / mrad_per_px, center[1] + SIGN * tilt_mrad[1] / mrad_per_px)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--zone-axis", required=True, help="round-7 zone_axis.json (2-fold estimates of every dataset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--diff", type=float, default=0.1)
    ap.add_argument("--ncol", type=int, default=6)
    a = ap.parse_args()
    import torch
    from session_followup import collect_passes, merge_rows
    from _style import plt, setup
    rows = merge_rows(collect_passes(a.results, a.trial))
    za = {r["set"]: r["symmetry"] for r in json.load(open(a.zone_axis))["session"]}
    setup()
    n = len(rows)
    nr = int(np.ceil(n / a.ncol))
    fig, axs = plt.subplots(nr, a.ncol, figsize=(2.45 * a.ncol, 2.75 * nr + 0.6))
    for ax in axs.flat:
        ax.set_axis_off()
    t = np.linspace(0, 2 * np.pi, 200)
    table = []
    for ax, r in zip(axs.flat, rows):
        run = Path(r["checkpoint"]).parent
        meta = torch.load(run / f"trial_{a.trial}.pt", weights_only=False)["meta"]
        mpp = float(meta["mrad_per_px"])
        cen = tuple(meta["exp_info"]["center_in_crop"])
        d = np.load(run / f"trial_{a.trial}_best.npz")
        exp, sim = np.asarray(d["target"], float), np.asarray(d["sim"], float)
        diff = (sim - exp) / exp.max()
        R = 30.0 / mpp
        spot, h, z = red_spot(diff, cen, R)
        b = za_px((r["tilt_y_mrad"], r["tilt_x_mrad"]), cen, mpp)
        s = za[r["name"][1:]]
        f = za_px(s["tilt_mrad"], cen, mpp)
        dist = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]) * mpp)
        row = {"name": r["name"], "tilt_mrad": [r["tilt_y_mrad"], r["tilt_x_mrad"]],
               "tilt_mag_mrad": float(np.hypot(r["tilt_y_mrad"], r["tilt_x_mrad"])), "thickness_A": r["thickness_A"],
               "loss": r["loss"], "spot_mrad": [(spot[0] - cen[0]) * mpp, (spot[1] - cen[1]) * mpp],
               "spot_height": h, "spot_z": z, "twofold_mrad": s["tilt_mrad"], "twofold_gate": s["significant"],
               "d_spot_bott_mrad": dist(spot, b), "d_twofold_bott_mrad": dist(f, b), "d_spot_twofold_mrad": dist(spot, f),
               "bott_inside_disk": bool(np.hypot(*np.subtract(b, cen)) * mpp < 30.0)}
        table.append(row)
        ax.imshow(diff, cmap="RdBu_r", vmin=-a.diff, vmax=a.diff)
        ax.plot(cen[1] + R * np.cos(t), cen[0] + R * np.sin(t), color="#555555", lw=0.6, ls="--")
        ax.plot(b[1], b[0], "o", ms=9, mfc="none", mec="#1a7f37", mew=1.8)
        ax.plot(f[1], f[0], "s", ms=7, mfc="#2a6fdb" if s["significant"] else "none", mec="#2a6fdb", mew=1.4, alpha=0.9)
        ax.plot(spot[1], spot[0], "x", ms=8, color="black", mew=1.6)
        ax.set_xlim(-0.5, diff.shape[1] - 0.5); ax.set_ylim(diff.shape[0] - 0.5, -0.5)
        ax.set_axis_on(); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r['name'][1:]}  |tilt| {row['tilt_mag_mrad']:.0f} mrad, {r['thickness_A']:.0f} Å\n"
                     f"spot–BOTT {row['d_spot_bott_mrad']:.1f}, 2-fold–BOTT {row['d_twofold_bott_mrad']:.1f} mrad",
                     fontsize=7.5, loc="left")
    fig.suptitle(f"(sim − exp)/max(exp) on ±{a.diff:g} (80×80 crop; dashed: BF disk). Green circle: zone axis of the BOTT "
                 "tilt. Blue square: 2-fold estimate (filled = passed the gate). Black ×: maximum of the smoothed "
                 "difference inside the disk", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()), h_pad=1.2)
    fig.savefig(a.out, dpi=110)
    json.dump(table, open(a.json, "w"), indent=1)
    for row in table:
        print(f"{row['name']} |tilt| {row['tilt_mag_mrad']:5.1f}  spot-BOTT {row['d_spot_bott_mrad']:5.1f}  "
              f"2fold-BOTT {row['d_twofold_bott_mrad']:5.1f} {'G' if row['twofold_gate'] else ' '}  spot z {row['spot_z']:5.1f}")


if __name__ == "__main__":
    main()
