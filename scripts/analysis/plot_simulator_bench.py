"""Figure for scripts/bench/simulator_si.py: time per evaluation and accuracy of the simulator variants.

    python scripts/analysis/plot_simulator_bench.py --json ~/scratch/bott-bench/simulator_si.json --out fig.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import SERIES, TEXT2, plt, setup  # noqa: E402

TY = np.round(np.arange(0.5, 4.01, 0.5), 2)
ORDER = ["abtem", "cupy exact", "cupy exact every2", "cupy window 512", "cupy window 384", "cupy window 256",
         "cupy exact step 0.5", "cupy exact step 0.75"]
LABEL = {"abtem": "abTEM (Dask)", "cupy exact": "cupy exact", "cupy exact every2": "cupy exact, every 2nd plane",
         "cupy window 512": "cupy window 512 px", "cupy window 384": "cupy window 384 px",
         "cupy window 256": "cupy window 256 px", "cupy exact step 0.5": "cupy exact, scan step 0.5 Å",
         "cupy exact step 0.75": "cupy exact, scan step 0.75 Å"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in json.loads(Path(a.json).read_text()) if "error" not in r]
    setup()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.35, 1, 1]})
    x = ax[0]
    y = np.arange(len(ORDER))
    for k, (tm, col) in enumerate(((400, SERIES[0]), (600, SERIES[1]))):
        v = [next((r["eval_s_median"] for r in rows if r["name"] == f"{n} t{tm}"), np.nan) for n in ORDER]
        x.barh(y + (k - 0.5) * 0.38, v, height=0.36, color=col, label=f"t_max {tm} Å")
        for yi, vi in zip(y, v):
            x.text(vi * 1.08, yi + (k - 0.5) * 0.38, f"{vi:.2g} s", va="center", fontsize=7.5, color=TEXT2)
    x.set_xscale("log")
    x.set_yticks(y, [LABEL[n] for n in ORDER], fontsize=8.5)
    x.invert_yaxis()
    x.set_xlabel("seconds per evaluation (profile stack, RTX 5000 Ada)")
    x.set_xlim(0.3, 150)
    x.legend(frameon=False, fontsize=8, loc="lower right")
    x.set_title("time per BO evaluation", fontsize=10)
    x = ax[1]
    for k, (tm, col) in enumerate(((400, SERIES[0]), (600, SERIES[1]))):
        v = [100 * next((r.get("d_loss_rel", np.nan) for r in rows if r["name"] == f"{n} t{tm}"), np.nan) for n in ORDER]
        x.barh(y + (k - 0.5) * 0.38, np.clip(v, 0, 40), height=0.36, color=col)
        for yi, vi in zip(y, v):
            if np.isfinite(vi):
                x.text(min(max(vi, 0), 40) + 0.6, yi + (k - 0.5) * 0.38, f"{vi:+.1f}%", va="center", fontsize=7.5,
                       color=TEXT2)
    x.set_yticks(y, [""] * len(y))
    x.invert_yaxis()
    x.set_xlim(0, 48)
    x.set_xlabel("best-plane loss vs cupy exact (%, clipped at 40)")
    x.set_title("accuracy at the Si 1758 optimum", fontsize=10)
    x = ax[2]
    for n, col, ls in (("cupy exact", "k", "-"), ("cupy window 512", SERIES[0], "-"), ("cupy window 384", SERIES[0], "--"),
                       ("cupy window 256", SERIES[0], ":"), ("cupy exact step 0.5", SERIES[3], "-"),
                       ("cupy exact step 0.75", SERIES[3], "--")):
        r = next((q for q in rows if q["name"] == f"{n} t600"), None)
        if r is None or "tilt_y_scan" not in r:
            continue
        s = np.asarray(r["tilt_y_scan"])
        x.plot(TY, s / s.min(), ls, color=col, lw=1.8, marker="o", ms=3.5, label=LABEL[n])
    x.set_xlabel("tilt_y (mrad), tilt_x 4.73, θ 94.21°")
    x.set_ylabel("loss / its minimum")
    x.set_ylim(0.99, 1.12)
    x.legend(frameon=False, fontsize=7.5)
    x.set_title("tilt_y scan through the optimum (t_max 600 Å)", fontsize=10)
    fig.savefig(a.out, dpi=130)
    print("->", a.out)


if __name__ == "__main__":
    main()
