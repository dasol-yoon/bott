"""Window-mode bench (scripts/bench/window_session.py output): loss profiles and the optimum shift per window size.

Top row: loss against thickness at the round-7 optimum (fixed tilt, rotation) per window, one panel per dataset.
Bottom: (a) thickness shift of the windowed optimum from the exact one against the exact thickness, per window,
(b) tilt shift, (c) speed-up. A window is "safe" for a thickness when the optimum is unchanged.

    python scripts/analysis/plot_window_bench.py --json window_*.json --out window_bench.png --summary window_bench.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    setup()
    runs = sorted((json.load(open(f)) for f in a.json), key=lambda d: d["thickness_bott"])
    wins = sorted({v["window"] for d in runs for v in d["variants"] if v["window"]})
    cmap = plt.get_cmap("viridis")
    col = {w: cmap(i / max(1, len(wins) - 1) * 0.9) for i, w in enumerate(wins)}
    col[None] = "black"
    fig = plt.figure(figsize=(3.3 * len(runs), 8.4))
    gs = fig.add_gridspec(2, len(runs) * 2)
    rows = []
    for i, d in enumerate(runs):
        x = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        ex = d["variants"][0]
        for v in d["variants"]:
            x.plot(v["profile_t"], v["profile_loss"], color=col[v["window"]], lw=2 if v["window"] is None else 1.3,
                   label="exact" if v["window"] is None else f"{v['window']} px")
            rows.append({"dataset": Path(d["config"]).stem, "t_exact": ex["best_thickness_A"], "t_max": d["t_max"],
                         "window": v["window"], "s_per_eval": v["s_per_eval"],
                         "speedup": ex["s_per_eval"] / v["s_per_eval"],
                         "loss_rel": v["best_loss"] / ex["best_loss"] - 1,
                         "dt_A": v["best_thickness_A"] - ex["best_thickness_A"],
                         "dtilt_mrad": float(np.hypot(v["tilt_y_min"] - ex["tilt_y_min"], v["tilt_x_min"] - ex["tilt_x_min"]))})
        x.axvline(ex["best_thickness_A"], color="#888", ls=":", lw=1)
        lo = min(min(v["profile_loss"]) for v in d["variants"])
        x.set_ylim(lo * 0.9, lo * 3)
        x.set_title(f"{Path(d['config']).stem}: exact optimum {ex['best_thickness_A']:.0f} Å", fontsize=9, loc="left")
        x.set_xlabel("thickness [Å]")
        if i == 0:
            x.set_ylabel("loss at the round-7 tilt")
            x.legend(fontsize=7)
    n3 = len(runs) * 2 // 3
    axs = [fig.add_subplot(gs[1, j * n3:(j + 1) * n3]) for j in range(3)]
    for w in wins:
        r = sorted([q for q in rows if q["window"] == w], key=lambda q: q["t_exact"])
        t = [q["t_exact"] for q in r]
        axs[0].plot(t, [q["dt_A"] for q in r], "o-", color=col[w], label=f"{w} px")
        axs[1].plot(t, [q["dtilt_mrad"] for q in r], "o-", color=col[w])
        axs[2].plot(t, [q["speedup"] for q in r], "o-", color=col[w])
    axs[0].axhline(0, color="#888", lw=0.8)
    axs[0].set_ylabel("windowed - exact thickness [Å]")
    axs[0].set_title("(a) Thickness of the windowed optimum", fontsize=9, loc="left")
    axs[0].legend(fontsize=7)
    axs[1].set_yscale("symlog", linthresh=0.5)
    axs[1].set_ylabel("|tilt shift| [mrad]")
    axs[1].set_title("(b) Tilt of the windowed optimum (line scans ±2 mrad)", fontsize=9, loc="left")
    axs[2].set_ylabel("speed-up over the exact engine")
    axs[2].set_yscale("log")
    axs[2].set_title("(c) Speed-up (2g.20gb A100 slice)", fontsize=9, loc="left")
    for x in axs:
        x.set_xlabel("exact optimum thickness [Å]")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)
    json.dump(rows, open(a.summary, "w"), indent=1)
    for q in rows:
        print(f"{q['dataset']} t {q['t_exact']:5.0f} window {str(q['window']):>5} x{q['speedup']:5.1f} dt {q['dt_A']:+6.0f} "
              f"dtilt {q['dtilt_mrad']:.2f} loss {q['loss_rel']:+.0%}")


if __name__ == "__main__":
    main()
