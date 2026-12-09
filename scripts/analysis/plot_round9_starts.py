"""Round-9 survey figure from scripts/survey/round9_table.py's JSON (core questions 2 and 3: where BOTT started, what
it found, how far apart; and the change from round 7).

    python scripts/analysis/plot_round9_starts.py round9_table.json --out round9_starts.png

Panels, datasets in acquisition order: (a) start -> result tilt distance, by init mode; (b) the I_BF thickness range
and estimate against the BOTT thickness (polished); (c, d) round 9 against round 7: tilt distance, thickness change.
"""
import argparse
import json

import numpy as np

import _style
from _style import plt

RANGE = "#d9d9d9"     # neutral: colour encodes only the init mode (panel a)
MODES = {"seed": ("BF & DF agree: seed", _style.SERIES[0]), "screen": ("screened candidates", _style.SERIES[1]),
         "wide": ("wide fallback", _style.SERIES[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _style.setup()
    rows = sorted(json.load(open(a.table)), key=lambda r: r["name"])
    n = len(rows)
    x = np.arange(n)
    names = [r["name"][1:] for r in rows]
    running = not all(r["finished"] for r in rows)
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)

    ax = axs[0]
    for mode, (lab, c) in MODES.items():
        k = [i for i, r in enumerate(rows) if r["tilt_init"]["mode"] == mode and "start_to_result_mrad" in r]
        if k:
            ax.plot(x[k], [rows[i]["start_to_result_mrad"] for i in k], "o", color=c, ms=6, label=lab)
    for i, r in enumerate(rows):
        if not r["finished"]:
            ax.plot(x[i], r.get("start_to_result_mrad", np.nan), "o", ms=9, mfc="none", mec=_style.TEXT2, mew=1)
    ax.axhline(3.0, color=_style.GRID, lw=1, zorder=0)
    ax.set_ylabel("start → BOTT tilt (mrad)")
    ax.set_title("(a) how far BOTT moved from its start" + (" (open ring: still running)" if running else ""))
    ax.legend(loc="upper left", fontsize=8)

    ax = axs[1]
    for i, r in enumerate(rows):
        lo, hi = r["t_range"]
        ax.plot([x[i], x[i]], [lo, hi], color=RANGE, lw=5, solid_capstyle="butt")
        est = [e for e in (r["thickness_init"]["estimates_A"] or []) if e is not None and np.isfinite(e)]
        if est:
            ax.plot([x[i]] * len(est), est, "_", color=_style.TEXT2, ms=12, mew=2)
        b = r["bott"]
        t = b.get("thickness_polished_A", b["thickness_A"])
        ax.plot(x[i], t, "o", color=_style.TEXT, ms=6, mfc=_style.TEXT if r["finished"] else "none")
        if r.get("thickness_at_range_edge"):
            ax.annotate("at range edge", (x[i], t), textcoords="offset points", xytext=(4, 4), fontsize=7,
                        color=_style.TEXT2)
    ax.plot([], [], color=RANGE, lw=5, label="I_BF range")
    ax.plot([], [], "_", color=_style.TEXT2, ms=12, mew=2, label="I_BF estimate (per candidate |tilt|)")
    ax.plot([], [], "o", color=_style.TEXT, ms=6, label="BOTT (exact polish" + ("; open: still running)" if running else ")"))
    ax.set_ylabel("thickness (Å)")
    ax.set_title("(b) thickness: I_BF start and range against BOTT")
    ax.legend(loc="upper left", fontsize=8)

    k = [i for i, r in enumerate(rows) if "r9_vs_r7_tilt_mrad" in r]
    ax = axs[2]
    ax.plot(x[k], [rows[i]["r9_vs_r7_tilt_mrad"] for i in k], "o", color=_style.TEXT, ms=6)
    ax.set_ylabel("tilt distance (mrad)")
    ax.set_title("(c) round 9 against round 7: tilt")
    ax = axs[3]
    ax.axhline(0, color=_style.GRID, lw=1, zorder=0)
    ax.plot(x[k], [rows[i]["r9_vs_r7_thickness_A"] for i in k], "o", color=_style.TEXT, ms=6)
    ax.set_ylabel("thickness change (Å)")
    ax.set_title("(d) round 9 against round 7: thickness (round 9 − round 7)")
    ax.set_xticks(x, names, rotation=90)
    ax.set_xlabel("dataset (acquisition time)")
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
