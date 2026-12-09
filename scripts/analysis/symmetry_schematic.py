"""Schematic of the 2-fold symmetry estimate of the zone axis behind bo.tilt_init auto (bott/laue.py symmetry).

A synthetic PACBED is built from the Bragg lines of the Si [110] zero-order Laue zone at a known tilt. The real
estimator (laue.prepare + laue.symmetry_map) is then run on it, so the figure shows what the code does:

  (a) every reflection g gives a deficit line inside the BF disk and an excess line outside it, perpendicular to g at
      distance lambda|g|/2 from the zone axis c; -g gives the mirror pair, so the line pattern is unchanged by a
      180-degree rotation about c (I(c + q) = I(c - q)); the BF-disk edge is symmetric about the disk centre O instead;
  (b) the pattern minus its rotation about O: the lines do not cancel;
  (c) minus its rotation about c: they cancel (only the disk edge, masked by prepare, remains);
  (d) the score S(c') = sum_p a(p) a(2c' - p) / sum a^2 of the high-passed log pattern a for every candidate c',
      all at once by one FFT self-convolution (its value at 2c'): the peak is the zone axis, c = +(tilt_y, tilt_x).

    python scripts/analysis/symmetry_schematic.py --out docs/reports/<report>/figures/symmetry_schematic.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402
from laue_schematic import ALPHA, LAM, zolz_110  # noqa: E402

from bott import laue  # noqa: E402


def synthetic_pacbed(c_mrad, n=128, mrad_per_px=1.0, gmax_mrad=16.0, width_mrad=0.6, seed=0):
    """Bright disk of radius ALPHA about O = the grid centre, dark deficit lines inside, bright excess lines outside
    (where the incident direction k - lambda g lies in the disk), weak diffuse background, Poisson-like noise.
    Coordinates: rows = y, cols = x, mrad; c_mrad = (row, col) of the zone axis relative to O."""
    ax = (np.arange(n) - n / 2) * mrad_per_px
    Y, X = np.meshgrid(ax, ax, indexing="ij")
    disk = np.hypot(Y, X) <= ALPHA
    img = np.where(disk, 1.0, 0.03 * np.exp(-np.hypot(Y, X) / 40))
    for gx, gy, *_ in zolz_110():
        gl = np.hypot(gx, gy)                          # lambda |g| in mrad
        if gl > gmax_mrad:
            continue
        u = np.array([gy, gx]) / gl                    # (row, col) unit vector along g
        d = (Y - c_mrad[0]) * u[0] + (X - c_mrad[1]) * u[1]
        amp = np.exp(-gl / 8.0)
        line_def = np.exp(-0.5 * ((d + gl / 2) / width_mrad) ** 2)
        line_exc = np.exp(-0.5 * ((d - gl / 2) / width_mrad) ** 2)
        inc_in_disk = np.hypot(Y - gy, X - gx) <= ALPHA  # k - lambda g inside the disk
        img = img * (1 - 0.6 * amp * line_def * disk)
        img = img + 0.4 * amp * line_exc * inc_in_disk * ~disk
    img = gaussian_filter(img, 0.7)
    rng = np.random.default_rng(seed)
    return rng.poisson(img * 2e4) / 2e4 + 1e-5, ax


def rotate180(img, c_px):
    """img(2c - p) by linear interpolation; c_px = (row, col) in pixels."""
    rr, cc = np.indices(img.shape, dtype=float)
    return map_coordinates(img, [2 * c_px[0] - rr, 2 * c_px[1] - cc], order=1, mode="constant", cval=np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tilt", type=float, nargs=2, default=[9.0, -6.0], help="zone axis c (row = tilt_y, col = tilt_x) mrad")
    a = ap.parse_args()
    setup()
    n, mpp = 128, 1.0
    c = np.array(a.tilt)
    img, axis = synthetic_pacbed(c, n, mpp)
    O_px = np.array([n / 2, n / 2])
    c_px = O_px + c / mpp
    L = np.log(img)
    ext = [axis[0], axis[-1], axis[-1], axis[0]]

    hp, mask = laue.prepare(img, O_px, ALPHA / mpp)
    est, info = laue.zone_axis_position(img, O_px, ALPHA / mpp, method="symmetry", search_mrad=40.0, mrad_per_px=mpp)

    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
    # (a) pattern, O, c, one +-g pair and a point pair p, 2c - p
    axs[0].imshow(L, cmap="magma", extent=ext, vmin=np.percentile(L, 2), vmax=np.percentile(L, 99.8))
    G = zolz_110()
    gx, gy = next((g[0], g[1]) for g in G if g[2] == 1 and g[3] == 1)      # the (1-11) reflection
    gl = np.hypot(gx, gy)
    u = np.array([gx, gy]) / gl                                            # (x, y) along g
    t = np.array([-u[1], u[0]])
    cx, cy = c[1], c[0]
    for s, col in ((-1, SERIES[0]), (1, SERIES[1])):                       # deficit lines of +g (s = -1) and -g
        p0 = np.array([cx, cy]) + s * u * gl / 2
        seg = np.array([p0 - 26 * t, p0 + 26 * t])
        axs[0].plot(seg[:, 0], seg[:, 1], color=col, lw=1.4, ls="--")
    axs[0].add_patch(plt.Circle((cx, cy), gl / 2, fill=False, color="white", lw=0.8, ls=":"))
    p = np.array([cx + 18, cy + 14]); q = 2 * np.array([cx, cy]) - p
    axs[0].plot([p[0], q[0]], [p[1], q[1]], color="white", lw=0.8)
    axs[0].plot(*p, "o", color="white", ms=5); axs[0].plot(*q, "o", color="white", ms=5)
    axs[0].annotate("p", p, xytext=(4, 4), textcoords="offset points", color="white", fontsize=9)
    axs[0].annotate("2c − p", q, xytext=(4, -10), textcoords="offset points", color="white", fontsize=9)
    axs[0].plot(0, 0, "+", color="white", ms=12, mew=1.6)
    axs[0].annotate("O", (0, 0), xytext=(5, -10), textcoords="offset points", color="white", fontsize=10)
    axs[0].plot(cx, cy, "x", color="#4fd1ff", ms=11, mew=2)
    axs[0].annotate("c", (cx, cy), xytext=(6, 4), textcoords="offset points", color="#4fd1ff", fontsize=10)
    axs[0].text(-58, 56, "+  O: BF-disk centre\n×  c: zone axis\n- -  deficit lines of +g, −g\n·····  radius λ|g|/2 about c", color="white", fontsize=7.5, va="bottom")
    axs[0].set_title("(a) deficit lines of +g and −g: mirror pair about c", fontsize=9.5, loc="left")

    # (b), (c) residual after a 180-degree rotation about O and about c, on the high-passed pattern
    for k, (cen, lab) in enumerate(((O_px, "O"), (c_px, "c")), start=1):
        r = gaussian_filter(hp, 1.0) - rotate180(gaussian_filter(hp, 1.0), cen)
        r = np.where(mask & np.isfinite(r), r, np.nan)
        axs[k].imshow(r, cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=ext)
        ins = np.hypot(*(np.indices(hp.shape) - O_px[:, None, None])) < ALPHA / mpp
        rms = np.sqrt(np.nanmean(r[ins] ** 2)) / np.sqrt(np.nanmean(gaussian_filter(hp, 1.0)[mask & ins] ** 2))
        axs[k].set_title(f"({'bc'[k - 1]}) a(p) − a(2{lab} − p), disk residual {rms:.2f}", fontsize=9.5, loc="left")
        axs[k].plot(0, 0, "+", color="black", ms=10, mew=1.4); axs[k].plot(cx, cy, "x", color="#0b5d63", ms=9, mew=1.8)

    # (d) the estimator's score map
    S = info["score"]
    R, C = info["rows_px"] * mpp, info["cols_px"] * mpp
    im = axs[3].imshow(S, cmap="viridis", extent=[C[0], C[-1], R[-1], R[0]])
    axs[3].set_xlim(-45, 45); axs[3].set_ylim(45, -45)
    axs[3].add_patch(plt.Circle((0, 0), 40, fill=False, color="white", lw=0.8, ls="--"))
    axs[3].plot(est[1] * mpp, est[0] * mpp, "o", mfc="none", color="#ff6b6b", ms=12, mew=1.8)
    axs[3].plot(cx, cy, "x", color="white", ms=8, mew=1.5)
    axs[3].set_title(f"(d) score S(c′): peak at ({est[0] * mpp:+.1f}, {est[1] * mpp:+.1f}), true ({c[0]:+.0f}, {c[1]:+.0f}) mrad",
                     fontsize=9.5, loc="left")
    fig.colorbar(im, ax=axs[3], fraction=0.046, pad=0.03)
    for x in axs[:3]:
        x.set_xlim(-60, 60); x.set_ylim(60, -60)
    for x in axs:
        x.set_xlabel("x (mrad)")
        x.set_ylabel("y (mrad)")
    fig.text(0.01, 0.01, "Synthetic Si [110] PACBED, 300 kV, 30 mrad: deficit lines inside the disk, excess lines outside, "
             "noise. Disk residual = rms of the difference / rms of the pattern, inside the BF disk. (b)-(d) use the high-passed log pattern of laue.prepare (disk edge masked). "
             "Dashed circle in (d): the ±40 mrad search region.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out, dpi=130)
    print(f"estimate {est * mpp} mrad, true {c}")


if __name__ == "__main__":
    main()
