"""Plot the tilt_y scan (scripts/analysis/tilt_y_scan.py) next to PtyRAD's residual slice lean along y.

    python scripts/analysis/plot_tilt_y_scan.py scan.json --lean 0 -0.06 --lean 2.33 -0.98 --out fig.png

--lean TY LEAN_Y: a PtyRAD reconstruction with fixed tilt_y = TY (same tilt_x as the scan) and its residual lean.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402


def vertex(x, y):
    i = int(np.argmin(y))
    i = min(max(i, 1), len(y) - 2)
    p = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    return -p[1] / (2 * p[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--lean", type=float, nargs=2, action="append", default=[], metavar=("TY", "LEAN"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    setup()
    d = json.loads(Path(a.scan).read_text())
    labs = [k for k in d if isinstance(d[k], list) and d[k] and isinstance(d[k][0], dict)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for c, lab in zip(SERIES, labs):
        x = np.array([r["ty"] for r in d[lab]])
        y = np.array([r["loss"] for r in d[lab]])
        v = vertex(x, y)
        ax[0].plot(x, y / y.min(), "o-", color=c, lw=2, ms=6, label=f"{lab}: minimum at {v:+.1f} mrad")
    ax[0].axhline(1, color=TEXT2, lw=0.8)
    ax[0].set_xlabel("tilt_y (mrad)")
    ax[0].set_ylabel("loss / minimum loss")
    ax[0].set_title(f"BOTT PACBED loss along tilt_y (tilt_x {d['tx']:+.2f}, θ {d['theta']:.1f}°)", fontsize=10)
    ax[0].legend(frameon=False, fontsize=9)
    if a.lean:
        L = np.array(a.lean)
        ax[1].axhline(0, color=TEXT2, lw=0.8)
        ax[1].plot(L[:, 0], L[:, 1], "s-", color=SERIES[2], lw=2, ms=7)
        if len(L) >= 2:
            p = np.polyfit(L[:, 0], L[:, 1], 1)
            z = -p[1] / p[0]
            ax[1].axvline(z, color=SERIES[2], lw=1, ls="--")
            ax[1].annotate(f"zero lean at {z:+.1f} mrad", (z, 0), xytext=(8, -18), textcoords="offset points",
                           color=TEXT2, fontsize=9)
        ax[1].set_xlim(ax[0].get_xlim())
        ax[1].set_xlabel("fixed tilt_y in PtyRAD (mrad)")
        ax[1].set_ylabel("residual slice lean along y (mrad)")
        ax[1].set_title("PtyRAD on the same data: residual lean along y", fontsize=10)
    fig.savefig(a.out, dpi=130)
    print("->", a.out)


if __name__ == "__main__":
    main()
