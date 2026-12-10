"""All datasets on the zero-tilt curve: beam on the square detector against thickness (scripts/synthetic/pacbed_stack.py).

Filled dots sit on the curve at the thickness the measured fraction implies (uncalibrated); open dots at 0 nm are
datasets measured above 100 %, which have no thickness on the curve.

    python scripts/analysis/plot_square_fraction.py --curve tilt0/curve.json --exp exp_square.json --out all.png
"""
import argparse
import json

import numpy as np

import _style
from _style import plt

ap = argparse.ArgumentParser()
for k in ("--curve", "--exp", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
c, e = json.load(open(a.curve)), json.load(open(a.exp))
t, y = np.array(c["thickness_A"]) / 10, 100 * np.array(c["square"])
mono = np.minimum.accumulate(y)
F = {n: 100 * v["square_bg"] for n, v in e.items()}
order = sorted(F, key=lambda n: -F[n])
_style.setup()
fig, ax = plt.subplots(figsize=(10, 8.4), constrained_layout=True)
ax.axvline(80, color=_style.GRID, lw=1.5, zorder=0)
ax.text(81, 100.62, "80 nm", fontsize=8.5, va="center", color=_style.TEXT2)
ax.plot(t, y, color=_style.SERIES[0], zorder=1)
ylab = np.linspace(100.6, 98.0, len(order))
XL = 150
for n, yl in zip(order, ylab):
    thick = int(n) >= 1857
    col = _style.SERIES[1] if thick else _style.TEXT2
    on = F[n] <= y[0]
    x = float(np.interp(-F[n], -mono, t)) if on else 0.0
    ax.plot([x, XL - 2], [F[n], yl], color=_style.GRID, lw=0.7, zorder=0)
    ax.plot(x, F[n], "o", ms=7, color=col, mfc=col if on else "white", mec="white" if on else col, mew=1.2, zorder=3,
            clip_on=False)
    ax.text(XL, yl, n + f"   {F[n]:.2f} %   " + (f"{x:.0f} nm" if on else "above 100 %"), fontsize=8.5, va="center",
            color=_style.TEXT)
    print(n, f"{F[n]:.2f}", f"{x:.0f}" if on else "above 100")
ax.errorbar(20, 98.1, yerr=0.33, color=_style.TEXT2, capsize=3, lw=1.5)
ax.text(24, 98.1, "typical uncertainty\n±0.33 % (±24 nm)", fontsize=8.5, va="center", color=_style.TEXT2)
ax.plot([], [], "o", color=_style.TEXT2, ms=7, label="thin datasets (1744–1848)")
ax.plot([], [], "o", color=_style.SERIES[1], ms=7, label="thick datasets (1857–1910)")
ax.plot([], [], color=_style.SERIES[0], label="simulation, zero tilt, 8 phonon configurations")
ax.legend(loc="lower left", fontsize=8.5)
ax.set_xlim(-3, 200)
ax.set_ylim(97.2, 100.75)
ax.set_xlabel("thickness (nm)")
ax.set_ylabel("beam on the square detector (%)")
ax.set_title("Si [110]: all 29 datasets on the zero-tilt curve (uncalibrated)")
fig.savefig(a.out)
