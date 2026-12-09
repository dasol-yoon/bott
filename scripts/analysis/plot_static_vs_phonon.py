"""Round 9: the static model against 4 frozen-phonon configurations on the experimental data.

(a) 1857 thickness profile, static and phonon, at the static BOTT tilt; (b) phonon profiles of thick datasets (two
branches); (c) best loss per dataset, static and phonon; (d) best thickness per dataset, with the phonon's other
local minima.

    python scripts/analysis/plot_static_vs_phonon.py --dir ~/scratch/bott-bench/r9/thick --out static_vs_phonon.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

import _style
from _style import plt

STATIC, PHONON = _style.SERIES[0], _style.SERIES[1]
THICK = {"1858": _style.SERIES[2], "1859": _style.SERIES[3], "1901": _style.SERIES[6], "1905": _style.SERIES[4]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    _style.setup()
    rows = sorted(json.load(open(d / "static_vs_phonon.json")), key=lambda r: r["name"])
    fig = plt.figure(figsize=(11, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])
    axd = fig.add_subplot(gs[2, :], sharex=axc)

    for f, lab, c in (("1857_static.npz", "static", STATIC), ("ph4/1857_ph4.npz", "4 phonon configurations", PHONON)):
        z = np.load(d / f)
        t, l = z["thickness_A"], z["loss"]
        axa.plot(t, l, color=c, lw=2, label=lab)
        i = int(np.argmin(l))
        axa.plot(t[i], l[i], "o", color=c, ms=8, mec="white", mew=2)
        axa.annotate(f"{l[i]:.2f} at {t[i]:.0f} Å", (t[i], l[i]), textcoords="offset points",
                     xytext=(-8, 8) if lab == "static" else (0, 12), ha="right" if lab == "static" else "center",
                     fontsize=8, color=_style.TEXT)
    axa.set_xlabel("thickness (Å)")
    axa.set_ylabel("pixel loss")
    axa.set_title("(a) 1857 at the static BOTT tilt: static has no minimum below 2400 Å")
    axa.legend(loc="upper right", fontsize=8)

    for n, c in THICK.items():
        z = np.load(d / f"ph4/{n}_ph4.npz")
        t, l = z["thickness_A"], z["loss"]
        sel = t >= 300
        axb.plot(t[sel], l[sel], color=c, lw=2, label=n)
    axb.axvline(1000, color=_style.GRID, lw=1, zorder=0)
    axb.text(990, axb.get_ylim()[1], "thin | thick ", ha="right", va="top", fontsize=8, color=_style.TEXT2)
    axb.set_xlabel("thickness (Å)")
    axb.set_ylabel("pixel loss (4 phonon configurations)")
    axb.set_title("(b) thick datasets: two minima, ~650-820 Å and ~1260-1850 Å")
    axb.legend(loc="upper right", fontsize=8, ncol=2)

    x = np.arange(len(rows))
    names = [r["name"] for r in rows]
    ls, lp = [r["loss_static"] for r in rows], [r["loss_phonon"] for r in rows]
    for i in x:
        axc.plot([i, i], [ls[i], lp[i]], color=_style.GRID, lw=2, zorder=0)
    axc.plot(x, ls, "o", color=STATIC, ms=7, mec="white", mew=1.5, label="static")
    axc.plot(x, lp, "o", color=PHONON, ms=7, mec="white", mew=1.5, label="4 phonon configurations")
    axc.set_ylabel("best pixel loss")
    axc.set_title("(c) best loss at the static BOTT tilt")
    axc.legend(loc="upper left", fontsize=8)

    ts, tp = [r["t_static"] for r in rows], [r["t_phonon"] for r in rows]
    for i in x:
        axd.plot([i, i], [ts[i], tp[i]], color=_style.GRID, lw=2, zorder=0)
    axd.plot(x, ts, "o", color=STATIC, ms=7, mec="white", mew=1.5, label="static best")
    axd.plot(x, tp, "o", color=PHONON, ms=7, mec="white", mew=1.5, label="phonon best")
    ox = [(i, m[0]) for i, r in enumerate(rows) for m in (r.get("other_minima") or [])]
    if ox:
        axd.plot([o[0] for o in ox], [o[1] for o in ox], "o", ms=7, mfc="none", mec=PHONON, mew=1.5,
                 label="phonon: other minimum within 0.1")
    axd.set_ylabel("thickness (Å)")
    axd.set_title("(d) best thickness at the static BOTT tilt")
    axd.legend(loc="upper left", fontsize=8)
    axd.set_xticks(x, names, rotation=90)
    plt.setp(axc.get_xticklabels(), visible=False)
    axd.set_xlabel("dataset (acquisition time)")
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
