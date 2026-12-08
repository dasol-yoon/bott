"""PtyRAD reconstructions with the object tilt held fixed: one column per run.

    python scripts/analysis/plot_ptyrad_check.py --run DIR LABEL [--run DIR LABEL ...] --out fig.png [--title T] [--json out.json]

Each DIR is (or contains) one PtyRAD output folder with model_iter*.hdf5 and *_ptyrad_log.txt.
Top row: depth-summed object phase, titled with the final loss_single from the log and the in-plane rotation recovered
from the Si 004 reflection. Bottom row: lateral displacement of each slice against depth. A reconstruction that already
holds the right tilt has no residual lean, so its lines are flat.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "calibrate"))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402
from mep_reference import analyse  # noqa: E402


def final_loss(d):
    logs = sorted(Path(d).rglob("*ptyrad_log.txt"))
    hits = re.findall(r"Iter: (\d+),.*?loss_single: ([0-9.]+)", logs[-1].read_text()) if logs else []
    return (int(hits[-1][0]), float(hits[-1][1])) if hits else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("DIR", "LABEL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="PtyRAD with the object tilt held fixed per column")
    ap.add_argument("--json")
    a = ap.parse_args()
    setup()
    n = len(a.run)
    fig, axs = plt.subplots(2, n, figsize=(3.4 * n, 6.6), constrained_layout=True, squeeze=False)
    lim, summary = 0.0, {}
    for j, (d, label) in enumerate(a.run):
        m = sorted(Path(d).rglob("model_iter*.hdf5"))[-1]
        res, ex = analyse(m)
        it, loss = final_loss(d)
        summary[label] = {"model": str(m), "iter": it, "loss_single": loss,
                          **{k: res[k] for k in ("tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg", "thickness_fwhm_A")}}
        ax = axs[0, j]
        ax.imshow(ex["zsum"], cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{label}\nloss {loss:.4f} (iter {it})   θ from 004: {res['inplane_rotation_deg']:.1f}°", fontsize=9)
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
        print(f"{label:28s} loss {loss}  lean ({res['tilt_y_mrad']:+.3f}, {res['tilt_x_mrad']:+.3f})  "
              f"theta {res['inplane_rotation_deg']:.2f}  FWHM {res['thickness_fwhm_A']:.0f} A")
    for ax in axs[1]:
        ax.set_ylim(-1.1 * lim, 1.1 * lim)
    fig.suptitle(a.title, fontsize=10)
    fig.savefig(a.out, dpi=130)
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
