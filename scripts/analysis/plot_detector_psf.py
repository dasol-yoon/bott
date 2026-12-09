"""Round-9 detector-blur figure: the fitted sigma against the window's k-step, and window engines against the full
canvas for three blur treatments.

    python scripts/analysis/plot_detector_psf.py --sigma sigma_vs_window.json --pad bench_1758.json \
        --sigma-bench bench_1758_sigma.json --out detector_psf.png

sigma_vs_window.json: fitted sigma per window (unpadded / padded); bench_1758.json: pad 1 vs auto (detector sigma on
every engine, 53cd8aa); bench_1758_sigma.json: detector sigma vs the window's own fit (scripts/synthetic/
bench_detect_pad.py).
"""
import argparse
import json

import numpy as np

import _style
from _style import plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", required=True)
    ap.add_argument("--pad", required=True)
    ap.add_argument("--sigma-bench", required=True)
    ap.add_argument("--det-mrad", type=float, default=0.997)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _style.setup()
    sg = json.load(open(a.sigma))
    pad = json.load(open(a.pad))["rows"]
    sb = json.load(open(a.sigma_bench))["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.4), constrained_layout=True)

    ax = axs[0]
    un = sg["unpadded"]
    x = [max(r["dk_mrad"]) / a.det_mrad for r in un]
    s = [r["sigma_px"] for r in un]
    full = s[-1]
    ax.plot(x, s, color=_style.SERIES[0], marker="o", ms=5, label="fitted σ (applied by the engine)")
    sw = [np.sqrt(max(full ** 2 - v ** 2, 0)) for v in s]
    ax.plot(x, sw, color=_style.SERIES[1], marker="o", ms=5, label="σ_window = √(σ_det² − σ²)")
    ax.axhline(full, color=_style.TEXT2, ls=":", lw=1.2)
    ax.text(x[0], full + 0.015, f"σ_det = {full:.2f} px (full canvas)", ha="right", va="bottom", color=_style.TEXT2,
            fontsize=8)
    for xi, r in zip(x, un):
        ax.annotate(str(r["window"] or "full"), (xi, r["sigma_px"]), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=7.5, color=_style.TEXT2)
    ax.set_xlabel("simulation k-step / detector pixel")
    ax.set_ylabel("σ (detector px)")
    ax.set_ylim(0, 0.8)
    ax.set_title("detector blur fitted to the vacuum, per window")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=8)

    def by(rows, **kw):
        return {r["window"]: r for r in rows if r["window"] is not None and all(r.get(k) == v for k, v in kw.items())}

    win_fit = by(sb, sigma_mode="window")
    det = by(sb, sigma_mode="one")
    padded = by(pad, pad_spec="auto")
    ws = sorted(win_fit)
    ax = axs[1]
    for c, (lab, d) in zip(_style.SERIES, [("window's own σ (BOTT)", win_fit), ("σ_det on every engine", det),
                                           ("σ_det + zero-padded detection", padded)]):
        w = [k for k in ws if k in d]
        ax.plot(w, [d[k]["loss_at_t"] for k in w], color=c, marker="o", ms=5, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(ws)
    ax.set_xlabel("window (px)")
    ax.set_ylabel("loss vs the full canvas")
    ax.set_title("1758 at 219 Å: model error of the window")
    ax.legend(fontsize=8)

    ax = axs[2]
    full_s = next(r["s_per_stack"] for r in sb if r["window"] is None)
    for c, (lab, d) in zip([_style.SERIES[0], _style.SERIES[2]],          # same colours as the middle panel
                           [("no padding", win_fit), ("zero-padded detection", padded)]):
        w = [k for k in ws if k in d]
        ax.plot(w, [d[k]["s_per_stack"] for k in w], color=c, marker="o", ms=5, label=lab)
    ax.axhline(full_s, color=_style.TEXT2, ls=":", lw=1.2)
    ax.text(ws[0], full_s * 1.05, f"full canvas {full_s:.1f} s", va="bottom", color=_style.TEXT2, fontsize=8)
    ax.set_xticks(ws)
    ax.set_xlabel("window (px)")
    ax.set_ylabel("seconds per stack (RTX 5000 Ada)")
    ax.set_title("cost")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.76))
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
