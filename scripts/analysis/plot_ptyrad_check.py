"""PtyRAD round trip of BOTT's own 4D simulation: one column per fixed object tilt.

    python scripts/analysis/plot_ptyrad_check.py RUN_ROOT --summary ptyrad_check_bott4d.json --out fig.png

RUN_ROOT holds one PtyRAD output folder per fixed tilt (truth, t0, neg, swap), each with model_iter*.hdf5.
Top row: depth-summed object phase, with the direction recovered for the Si 004 reflection.
Bottom row: lateral displacement of each slice against depth. A reconstruction that already holds the correct tilt has
no residual lean, so its lines are flat.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "calibrate"))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402
from mep_reference import analyse  # noqa: E402

RUNS = [("truth", "BOTT input tilt", "bott_input (1.2,-2.1)"), ("t0", "zero tilt", "zero"),
        ("neg", "negated tilt", "negated (-1.2,2.1)"), ("swap", "axes swapped", "swapped (-2.1,1.2)")]


def last_model(d):
    return sorted(Path(d).rglob("model_iter*.hdf5"))[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    setup()
    summ = json.loads(Path(a.summary).read_text())
    fig, axs = plt.subplots(2, len(RUNS), figsize=(3.4 * len(RUNS), 6.6), constrained_layout=True)
    lim = 0
    for j, (sub, label, key) in enumerate(RUNS):
        m = last_model(Path(a.root) / sub)
        res, ex = analyse(m)
        loss = summ["fixed_tilt_final_loss_single"][key]
        ax = axs[0, j]
        ax.imshow(ex["zsum"], cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{label}\nloss {loss:.4f}   θ from 004: {res['inplane_rotation_deg']:.1f}°", fontsize=9)
        g = ex["good"]
        z = ex["z"][g]
        dy, dx = ex["disp"][g, 0] * res["dx_A"], ex["disp"][g, 1] * res["dx_A"]
        lim = max(lim, np.abs(dy).max(), np.abs(dx).max())
        ax = axs[1, j]
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.plot(z, dy, "o-", color=SERIES[0], ms=4, lw=1.5, label="row (y)")
        ax.plot(z, dx, "s-", color=SERIES[1], ms=4, lw=1.5, label="col (x)")
        ax.set_xlabel("depth rel. reference slice (Å)")
        ax.set_title(f"residual lean ({res['tilt_y_mrad']:+.2f}, {res['tilt_x_mrad']:+.2f}) mrad", fontsize=9)
        if j == 0:
            ax.set_ylabel("slice displacement (Å)")
            ax.legend(fontsize=8, frameon=False)
    for ax in axs[1]:
        ax.set_ylim(-1.1 * lim, 1.1 * lim)
    fig.suptitle("PtyRAD v1 on BOTT's 4D simulation (Si [110], θ 35°, tilt (+1.2, −2.1) mrad, 202 Å): "
                 "object tilt held fixed per column", fontsize=10)
    fig.savefig(a.out, dpi=130)
    print("->", a.out)


if __name__ == "__main__":
    main()
