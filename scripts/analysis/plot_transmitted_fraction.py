"""Round 9: thickness from the fraction scattered into 40-60 mrad, against the BOTT thickness branches.

(a) Thin datasets: measured annulus fraction against the simulated one at the phonon BOTT thickness, and the
calibration line A_exp = e + k A_sim. (b) Thick datasets: the thickness the measured fraction implies (band: +-1
residual sd of the calibration) against BOTT's thin- and thick-branch thicknesses.

    python scripts/analysis/plot_transmitted_fraction.py --compare compare.json --branch branch_fits.json --out ftrans.png
"""
import argparse
import json

import numpy as np

import _style
from _style import plt

MEAS, THIN, THICK = _style.TEXT, _style.SERIES[0], _style.SERIES[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _style.setup()
    c = json.load(open(a.compare))["annulus"]
    br = json.load(open(a.branch))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.4]})

    f = c["fit"]
    x = np.array([v["A_sim"] for v in c["thin"].values()])
    y = np.array([v["A_exp"] for v in c["thin"].values()])
    xx = np.linspace(0, max(x.max(), 0.045), 50)
    ax.plot(xx, xx, color=_style.GRID, lw=1.5, zorder=0)
    ax.text(0.040, 0.0405, "exp = sim", fontsize=8, color=_style.TEXT2, ha="right", va="bottom")
    ax.plot(xx, f["e"] + f["k"] * xx, color=_style.TEXT2, lw=1.5, zorder=1)
    ax.plot(x, y, "o", color=MEAS, ms=6, mec="white", mew=1.2, zorder=2)
    ax.text(0.0445, 0.002, f"thin datasets: exp = {f['e']:.4f} + {f['k']:.3f} × sim\nresidual sd {f['resid_sd']:.4f}; "
            f"leave-one-out t rms {f['loo_rms_A']:.0f} Å", fontsize=8, color=_style.TEXT, va="bottom", ha="right")
    for n, r in c["thick"].items():
        ax.axhline(r["A_exp"], xmin=0.93, xmax=1.0, color=THICK, lw=1)
    ax.text(0.0445, 0.0172, "thick datasets\n(measured)", fontsize=7.5, color=_style.TEXT2, ha="right", va="top")
    ax.set_xlim(0, 0.045)
    ax.set_ylim(0, 0.045)
    ax.set_xlabel("simulated fraction in 40–60 mrad (phonon BOTT t, BOTT tilt)")
    ax.set_ylabel("measured fraction in 40–60 mrad")
    ax.set_title("(a) calibration on the 20 thin datasets")

    names = list(c["thick"])
    xi = np.arange(len(names))
    for i, n in enumerate(names):
        r = c["thick"][n]
        lo, hi = r["t_fit_range"]
        bx.plot([i, i], [lo, hi], color=_style.TEXT2, lw=6, solid_capstyle="butt", alpha=0.35)
    bx.plot(xi, [c["thick"][n]["t_fit"] for n in names], "o", color=MEAS, ms=7, mec="white", mew=1.2,
            label="from the 40–60 mrad fraction (±1 sd)")
    tn = [br[n]["thin"]["thickness_A"] if "thin" in br[n] else np.nan for n in names]
    tk = [br[n]["thick"]["thickness_A"] for n in names]
    bx.plot(xi, tn, "s", color=THIN, ms=7, mec="white", mew=1.2, label="BOTT thin branch")
    bx.plot(xi, tk, "D", color=THICK, ms=7, mec="white", mew=1.2, label="BOTT thick branch")
    bx.set_xticks(xi, names)
    bx.set_ylim(0, 2000)
    bx.set_ylabel("thickness (Å)")
    bx.set_xlabel("dataset")
    bx.set_title("(b) thick datasets: what the scattered intensity says")
    bx.legend(loc="upper right", fontsize=8)
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
