"""Heat maps of the loss over (tilt_y, tilt_x) at several thicknesses, from scripts/analysis/landscape.py output.

    python scripts/analysis/plot_landscape.py LANDSCAPE.npz --out fig.png [--t 120 180 228 280] \
        [--ref -0.1 2.4 228 --ref-label "MEP"] [--best ty tx t --best-label "BO"]

Axes follow the detector frame as displayed: tilt_x to the right (+col), tilt_y downwards (+row).
Colour: log10(loss / min loss) on one sequential hue (light = near the best fit).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _style import SEQ, SERIES, TEXT2, mark, plt, setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=float, nargs="*", default=None)
    ap.add_argument("--ref", type=float, nargs=3, default=None, metavar=("TY", "TX", "T"))
    ap.add_argument("--ref-label", default="reference")
    ap.add_argument("--best", type=float, nargs=3, default=None, metavar=("TY", "TX", "T"))
    ap.add_argument("--best-label", default="BO best")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    setup()
    d = np.load(a.npz, allow_pickle=True)
    L, t, ty, tx = d["loss"], d["thickness"], d["tilt_y"], d["tilt_x"]
    lmin = np.nanmin(L)
    k = np.unravel_index(np.nanargmin(L), L.shape)
    gbest = (ty[k[0]], tx[k[1]], t[k[2]])
    ts = a.t or [t[k[2]] * f for f in (0.5, 0.75, 1.0, 1.25)]
    idx = [int(np.argmin(np.abs(t - v))) for v in ts]
    n = len(idx) + 2
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 3.0), constrained_layout=True)
    ext = [tx[0] - (tx[1] - tx[0]) / 2, tx[-1] + (tx[1] - tx[0]) / 2, ty[-1] + (ty[1] - ty[0]) / 2,
           ty[0] - (ty[1] - ty[0]) / 2]
    vmax = np.nanpercentile(np.log10(L[..., idx] / lmin), 99)
    for ax, i in zip(axs, idx):
        im = ax.imshow(np.log10(L[..., i] / lmin), extent=ext, cmap=SEQ, vmin=0, vmax=vmax, origin="upper")
        j = np.unravel_index(np.nanargmin(L[..., i]), L[..., i].shape)
        ax.plot(tx[j[1]], ty[j[0]], "o", ms=5, mfc="none", mec=SERIES[1], mew=1.5)
        ax.set_title(f"t = {t[i]:.0f} Å")
        ax.set_xlabel("tilt_x (mrad)")
    axs[0].set_ylabel("tilt_y (mrad)")
    fig.colorbar(im, ax=axs[len(idx) - 1], shrink=0.8, label="log10(loss / min)")
    # min over thickness and the thickness that achieves it
    ax = axs[-2]
    im2 = ax.imshow(np.log10(np.nanmin(L, -1) / lmin), extent=ext, cmap=SEQ, origin="upper")
    ax.set_title("min over t")
    ax.set_xlabel("tilt_x (mrad)")
    fig.colorbar(im2, ax=ax, shrink=0.8)
    for axx in axs[:-1]:
        if a.ref:
            mark(axx, a.ref[1], a.ref[0], a.ref_label, color=SERIES[0])
        if a.best:
            mark(axx, a.best[1], a.best[0], a.best_label, color=SERIES[3], marker="x")
    ax = axs[-1]
    ax.plot(t, L[k[0], k[1]], color=SERIES[0], label=f"grid best tilt ({gbest[0]:+.1f}, {gbest[1]:+.1f})")
    if a.ref:
        jy, jx = int(np.argmin(np.abs(ty - a.ref[0]))), int(np.argmin(np.abs(tx - a.ref[1])))
        ax.plot(t, L[jy, jx], color=SERIES[1], label=f"{a.ref_label} tilt (grid {ty[jy]:+.1f}, {tx[jx]:+.1f})")
        ax.axvline(a.ref[2], color=TEXT2, lw=1, ls="--")
    ax.set_xlabel("thickness (Å)")
    ax.set_ylabel("loss")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("loss vs thickness")
    h, lab = axs[0].get_legend_handles_labels()
    if h:
        fig.legend(h[:2], lab[:2], loc="lower center", ncol=2, bbox_to_anchor=(0.4, -0.08), fontsize=8)
    fig.suptitle(a.title or f"{Path(a.npz).stem}: theta = {float(d['theta']):.1f} deg; grid best "
                 f"(tilt_y, tilt_x, t) = ({gbest[0]:+.1f}, {gbest[1]:+.1f}, {gbest[2]:.0f} Å)", fontsize=10)
    fig.savefig(a.out)
    print(f"grid best: tilt_y {gbest[0]:+.2f} tilt_x {gbest[1]:+.2f} t {gbest[2]:.1f} loss {lmin:.4g} -> {a.out}")


if __name__ == "__main__":
    main()
