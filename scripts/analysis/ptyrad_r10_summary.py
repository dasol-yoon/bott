"""Round-10 summary figures and the data behind the report's table.

    python scripts/analysis/ptyrad_r10_summary.py --r10 final/r10.json --r9 r9_table.json --out DIR [--passes DIR ...]

    r10_summary.json   per dataset: BOTT and PtyRAD thickness, thickness of each quarter of the field, lean, the tilt they
                       imply (PtyRAD's propagator moves the probe by -dz tan(tilt), so true tilt = fixed tilt + lean), and
                       the start the BF/DF estimators gave BOTT; --passes adds the thickness of earlier runs (DIR/<name>/)
    thickness.png      BOTT against PtyRAD per dataset
    lean.png           PtyRAD's y lean against (BF/DF start - BOTT), the seeded datasets
    readout.png        why half of the peak reads 1820 and 1822 thin
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptyrad_r10_readout import depth_profile, edges, fwhm, load, readout

INK, MUTE, TEAL, ORANGE, BLUE = "#14161a", "#8a9096", "#0b5d63", "#eb6834", "#2a78d6"


def width(p, dz):
    t, b = edges(p, dz)
    return (len(p) * dz if b is None else b) - (0 if t is None else t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r10", required=True), ap.add_argument("--r9", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--passes", nargs="*", default=[])
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTE, "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    out = Path(a.out)
    r9 = {r["name"]: r for r in json.load(open(a.r9))}
    rows = []
    for r in json.load(open(a.r10)):
        obj, dx, dz = load(r["model"])
        hy, hx = obj.shape[1] // 2, obj.shape[2] // 2
        q = [width(depth_profile(obj[:, y, x]), dz) for y in (slice(None, hy), slice(hy, None))
             for x in (slice(None, hx), slice(hx, None))]
        s = r9[r["name"]]
        row = {k: r[k] for k in ("name", "bott_tilt_mrad", "bott_thickness_A", "thickness_A", "thickness_halfpeak_A", "top_A",
                                 "bottom_A", "box_A", "dz_A", "contained", "lean_mrad", "lean_spread_mrad",
                                 "lean_top_bottom_mrad", "loss", "iter", "profile")}
        row |= {"quarters_A": q, "start": s["tilt_init"]["start"], "start_mode": s["tilt_init"]["mode"],
                "implied_tilt_mrad": [t + l for t, l in zip(r["bott_tilt_mrad"], r["lean_mrad"])],
                "cast_mrad": [p - t for p, t in zip(s["tilt_init"]["start"], r["bott_tilt_mrad"])], "passes": {}}
        for d in a.passes:
            m = sorted(Path(d).glob(f"{r['name']}/*/model_iter*.hdf5"))
            if m:
                row["passes"][Path(d).name] = readout(*load(m[-1]))["thickness_A"]
        rows.append(row)
        print(r["name"], f"{row['bott_thickness_A']:.0f} {row['thickness_A']:.0f}", np.round(q).tolist(), row["passes"], flush=True)
    json.dump(rows, open(out / "r10_summary.json", "w"), indent=1)

    o = sorted(rows, key=lambda r: r["bott_thickness_A"])
    fig, ax = plt.subplots(figsize=(8.6, 6.2), constrained_layout=True)
    for i, r in enumerate(o):
        b, p = r["bott_thickness_A"] / 10, r["thickness_A"] / 10
        ax.plot([b, p], [i, i], color="#c9ced3", lw=2, zorder=1)
        ax.plot(b, i, "o", ms=8, color=ORANGE, zorder=3, label="BOTT" if not i else None)
        ax.plot(p, i, "o", ms=8, color=BLUE, zorder=2, label="PtyRAD" if not i else None)
        ax.text(43, i, (f"{100 * (p / b - 1):+.0f} %".replace("-", "−") if abs(p / b - 1) >= 0.005 else "0 %") + ("" if r["contained"] else " (at least)"), va="center", fontsize=9)
    ax.set_yticks(range(len(o)), [r["name"][1:] for r in o])
    ax.set_xlim(8, 48), ax.set_xticks([10, 20, 30, 40]), ax.set_xlabel("thickness (nm)"), ax.grid(axis="x", color="#e8eaec"), ax.set_axisbelow(True)
    ax.text(43, len(o) - 0.3, "PtyRAD − BOTT", fontsize=9, color="#555b61")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(out / "thickness.png", dpi=140)

    s = [r for r in rows if r["start_mode"] == "seed"]
    x, y = np.array([r["cast_mrad"][0] for r in s]), np.array([r["lean_mrad"][0] for r in s])
    k, c = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(6.6, 5), constrained_layout=True)
    g = np.array([-2.3, 3.8])
    ax.plot(g, k * g + c, color=TEAL, lw=2), ax.plot(x, y, "o", ms=8, color=TEAL)
    off = {"s1806": (-36, 4), "s1808": (8, -10), "s1811": (-32, 6), "s1837": (8, -4), "s1835": (-32, -12), "s1814": (-32, 5)}
    for r, u, v in zip(s, x, y):
        ax.annotate(r["name"][1:], (u, v), xytext=off.get(r["name"], (8, -4)), textcoords="offset points", fontsize=9)
    ax.axhline(0, color=MUTE, lw=0.8), ax.axvline(0, color=MUTE, lw=0.8)
    ax.set_xlabel("BF/DF start − BOTT, y tilt (mrad)"), ax.set_ylabel("PtyRAD lean, y (mrad)")
    print(f"seeded: r {np.corrcoef(x, y)[0, 1]:.2f}, lean = {k:.2f} x {c:+.2f}, n {len(s)}")
    fig.savefig(out / "lean.png", dpi=140)

    names = [r for r in rows if r["name"] in ("s1806", "s1820", "s1822")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True, sharey=True)
    for ax, r in zip(axs, names):
        p, dz = np.array(r["profile"]), r["dz_A"]
        z = (np.arange(len(p)) + 0.5) * dz / 10
        t, b = (v / 10 for v in (r["top_A"], r["bottom_A"]))
        lev = float(np.interp(b, z, p))
        h0, h1 = (v / 10 for v in fwhm(p, dz))
        ax.plot(z, p, color=INK, lw=2)
        ax.plot([h0, h1], [0.5] * 2, color=MUTE, lw=2, ls="--"), ax.plot([t, b], [lev] * 2, color=BLUE, lw=3)
        ax.text(0.03, 0.97, f"half of the peak:\n{h1 - h0:.1f} nm", transform=ax.transAxes, va="top", fontsize=9, color="#6b7177")
        ax.text(0.03, 0.82, f"half of typical:\n{b - t:.1f} nm", transform=ax.transAxes, va="top", fontsize=9, color=BLUE)
        ax.set_title(f"{r['name'][1:]} (BOTT {r['bott_thickness_A'] / 10:.1f} nm)", loc="left", fontsize=11)
        ax.set_xlabel("depth (nm)"), ax.set_ylim(-0.12, 1.06), ax.grid(axis="y", color="#e8eaec")
    axs[0].set_ylabel("crystal signal per slice")
    fig.savefig(out / "readout.png", dpi=140)


if __name__ == "__main__":
    main()
