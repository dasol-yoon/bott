"""Schematic of the Laue-circle geometry behind bo.tilt_init (bott/laue.py), Si [110] at 300 kV, 30 mrad.

    python scripts/analysis/laue_schematic.py --out docs/reports/<report>/figures/laue_schematic.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Arc, Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402

LAM = 0.019687           # A, 300 kV
A_SI = 5.431
ALPHA = 30.0             # mrad


def zolz_110(hmax=6, lmax=8):
    """Allowed Si [110] ZOLZ reflections (h, -h, l) -> angle positions (x along [1-10], y along [001]) in mrad."""
    pts = []
    for h in range(-hmax, hmax + 1):
        for l in range(-lmax, lmax + 1):
            odd = h % 2 and l % 2
            even = (h % 2 == 0) and (l % 2 == 0) and ((2 * h * 0 + l) % 4 == 0 if h % 2 == 0 else False)
            # diamond: all odd, or all even with h + k + l = 4n (k = -h -> l = 4n)
            if (h, l) != (0, 0) and (odd or (h % 2 == 0 and l % 4 == 0)):
                pts.append((h * np.sqrt(2) / A_SI * LAM * 1e3, l / A_SI * LAM * 1e3, h, l))
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tilt", type=float, nargs=2, default=[13.0, 7.0], help="zone-axis position c (x, y) mrad")
    a = ap.parse_args()
    setup()
    c = np.array(a.tilt)
    G = zolz_110()
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)

    # (a) side view: Ewald sphere, ZOLZ plane, tilted beam (angles exaggerated)
    x = ax[0]
    R = 10.0
    tau = np.deg2rad(14)                                  # exaggerated tilt
    ctr = np.array([-R * np.sin(tau), R * np.cos(tau)])   # sphere centre: k points from it to the origin O
    th = np.linspace(-np.pi / 2 - 0.55, -np.pi / 2 + 0.55, 200)
    x.plot(ctr[0] + R * np.cos(th), ctr[1] + R * np.sin(th), color=SERIES[0], lw=2, label="Ewald sphere (radius 1/λ)")
    gx = np.arange(-6, 7) * 0.9
    x.plot(gx, 0 * gx, "o", color=TEXT2, ms=4)
    x.plot(gx, 0 * gx - 1.6, "o", color=TEXT2, ms=3, alpha=0.5)
    x.axhline(0, color=TEXT2, lw=0.8, ls=":")
    x.text(5.6, 0.25, "ZOLZ", color=TEXT2, fontsize=9)
    x.text(5.6, -1.35, "FOLZ", color=TEXT2, fontsize=9, alpha=0.7)
    x.annotate("", xy=(0, 0), xytext=tuple(ctr), arrowprops=dict(arrowstyle="->", color=SERIES[1], lw=2))
    x.text(ctr[0] * 0.55 - 0.9, ctr[1] * 0.55, "k (incident)", color=SERIES[1], fontsize=9)
    x.plot([ctr[0], ctr[0]], [ctr[1], 0], color=SERIES[2], lw=1.2, ls="--")
    x.annotate("", xy=(ctr[0], 0.0), xytext=(0, 0.0), arrowprops=dict(arrowstyle="<->", color=SERIES[2], lw=1.5))
    x.text(ctr[0] / 2 - 0.4, 0.3, "K_t = τ/λ", color=SERIES[2], fontsize=9)
    x.text(ctr[0] - 0.2, 4.0, "zone axis\n[110]", color=SERIES[2], fontsize=9, ha="right")
    # intersection of the sphere with the ZOLZ plane (y = 0): x = ctr_x +- sqrt(R^2 - ctr_y^2)
    dx = np.sqrt(R ** 2 - ctr[1] ** 2)
    for s in (-1, 1):
        x.plot(ctr[0] + s * dx, 0, "o", color=SERIES[3], ms=9, mfc="none", mew=2)
    x.text(0, -0.75, "O", ha="center", fontsize=10)
    x.text(ctr[0] - dx, -0.8, "excited", color=SERIES[3], fontsize=9, ha="center")
    x.set_xlim(-7.5, 6.8)
    x.set_ylim(-2.4, 11)
    x.set_aspect("equal")
    x.axis("off")
    x.set_title("(a) side view: a tilt τ shifts the Ewald sphere sideways;\nit cuts the ZOLZ plane in the Laue circle",
                fontsize=10)

    # (b) plan view, one incident direction: the Laue circle through O centred on the zone axis c
    x = ax[1]
    rL = np.hypot(*c)
    on = np.abs(np.hypot(G[:, 0] - c[0], G[:, 1] - c[1]) - rL) < 1.2
    x.plot(G[:, 0], G[:, 1], "o", color=TEXT2, ms=4, alpha=0.6)
    x.plot(G[on, 0], G[on, 1], "o", color=SERIES[3], ms=8, mfc="none", mew=2, label="excited (on the circle)")
    x.add_patch(Circle(tuple(c), rL, fill=False, color=SERIES[0], lw=2, label="Laue circle"))
    x.plot(0, 0, "s", color="k", ms=6)
    x.text(1.0, -2.2, "O (transmitted beam)", fontsize=8)
    x.plot(*c, "+", color=SERIES[2], ms=14, mew=2.5)
    x.text(c[0] + 1, c[1] + 1, "c = zone axis\n(= object tilt τ)", color=SERIES[2], fontsize=9)
    x.annotate("", xy=tuple(c), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=SERIES[2], lw=1.2))
    for lab, (h, l) in (("111", (1, 1)), ("002", (0, 2)), ("220", (2, 0))):
        g = np.array([h * np.sqrt(2) / A_SI * LAM * 1e3, l / A_SI * LAM * 1e3])
        x.text(g[0] + 0.4, g[1] + 0.4, lab, fontsize=7, color=TEXT2)
    x.set_xlim(-25, 40)
    x.set_ylim(-25, 40)
    x.set_aspect("equal")
    x.set_xlabel("mrad")
    x.legend(frameon=False, fontsize=8, loc="lower right")
    x.set_title("(b) plan view, one incident direction (Si [110], λg in mrad)", fontsize=10)

    # (c) PACBED: every incident direction q in the disk has its own Laue circle, all centred on c
    x = ax[2]
    x.add_patch(Circle((0, 0), ALPHA, color=SERIES[0], alpha=0.12, lw=0))
    x.add_patch(Circle((0, 0), ALPHA, fill=False, color=SERIES[0], lw=1.5))
    rng = np.random.default_rng(3)
    qs = rng.uniform(-1, 1, (400, 2)) * ALPHA
    qs = qs[np.hypot(*qs.T) < ALPHA][:9]
    for q in qs:
        x.add_patch(Circle(tuple(c), np.hypot(*(q - c)), fill=False, color=SERIES[0], lw=0.6, alpha=0.5))
        x.plot(*q, ".", color=SERIES[0], ms=4)
    # Bragg (deficit / excess) lines of a few reflections: tangent to circles of radius lambda|g|/2 about c
    for h, l in ((1, 1), (1, -1), (0, 4), (2, 0), (1, 3), (1, -3), (3, 1), (3, -1)):
        g = np.array([h * np.sqrt(2) / A_SI * LAM * 1e3, l / A_SI * LAM * 1e3])
        gh = g / np.hypot(*g)
        tB = np.hypot(*g) / 2
        t = np.array([-gh[1], gh[0]])
        for s, col in ((-1, SERIES[1]), (1, SERIES[3])):
            p0 = c + s * tB * gh
            seg = np.array([p0 - 60 * t, p0 + 60 * t])
            x.plot(seg[:, 0], seg[:, 1], color=col, lw=0.9, alpha=0.8)
    for r in (3.1, 5.1, 6.0, 7.3):
        x.add_patch(Circle(tuple(c), r, fill=False, color="k", lw=0.6, ls=":"))
    x.plot(*c, "+", color=SERIES[2], ms=14, mew=2.5)
    x.add_patch(plt.Rectangle((-40, -40), 80, 80, fill=False, color=TEXT2, lw=1, ls="--"))
    x.text(-39, 36.5, "detector crop (80 px)", fontsize=8, color=TEXT2)
    x.plot([], [], color=SERIES[1], label="deficit lines (Bragg, in the disk)")
    x.plot([], [], color=SERIES[3], label="excess lines (diffracted)")
    x.plot([], [], color=SERIES[0], lw=0.6, label="Laue circles of individual q")
    x.set_xlim(-45, 45)
    x.set_ylim(-45, 45)
    x.set_aspect("equal")
    x.set_xlabel("mrad")
    x.legend(frameon=False, fontsize=7.5, loc="lower left")
    x.set_title("(c) PACBED = sum over the 30 mrad disk: lines tangent to\ncircles of radius λ|g|/2 about c; arcs concentric about c",
                fontsize=10)
    fig.savefig(a.out, dpi=130)
    print("->", a.out)


if __name__ == "__main__":
    main()
