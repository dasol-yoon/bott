"""tcBF defocus recovery on simulated crystals of known C10, and the real-data line searches (tcbf_c10_curves.py output).

(a) Sobel focus score against C10 for the simulations at tilt 0 (normalised, offset per case), with the true mid-plane
    C10 (entrance + t/2) marked: a comb of peaks that brackets the truth, the maximum on either side of it.
(b) Error of three readouts of the curve against the true mid-plane, per thickness: the AD refinement from the
    line-search maximum (preparation/acbf.py, current), the midpoint of the two highest peaks, and the centroid of
    the curve above 30 % of its maximum.
(c) The real datasets' curves, with the box mid-plane implied by the round-7 BOTT thickness unknown (no truth).

    python scripts/analysis/plot_tcbf_c10.py --curves curves.json --out tcbf_c10.png --json tcbf_c10.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
SIM = re.compile(r"sim_t(\d+)_ty(-?\d+)_tx(-?\d+)_c(-?\d+)")


def readouts(c10, score):
    x, s = np.asarray(c10), np.asarray(score) / max(score)
    mx = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] >= s[i + 1] and s[i] > 0.1]
    top2 = sorted(sorted(mx, key=lambda i: -s[i])[:2])
    w = np.where(s > 0.3, s, 0.0)
    return {"top2_mid": float(x[top2].mean()), "centroid": float((w * x).sum() / w.sum()),
            "peaks": [float(x[i]) for i in mx]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    setup()
    d = json.load(open(a.curves))
    sims, real = [], []
    for k, v in d.items():
        m = SIM.search(k)
        r = readouts(v["c10"], v["score"])
        if m:
            t, ty, c = float(m.group(1)), float(m.group(2)), float(m.group(4))
            sims.append({"key": k, "t": t, "tilt": ty, "entrance": c, "mid_true": c + t / 2, "ad": v["ad_mid"], **r,
                         "c10": v["c10"], "score": v["score"]})
        else:
            real.append({"key": k.split("_")[0], "ad": v["ad_mid"], **r, "c10": v["c10"], "score": v["score"]})
    sims.sort(key=lambda q: (q["t"], q["tilt"], q["entrance"]))
    fig, ax = plt.subplots(1, 3, figsize=(17, 7.5), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    cmap = plt.get_cmap("viridis")
    tcol = {100: cmap(0.1), 250: cmap(0.5), 500: cmap(0.85)}
    y0 = 0
    for q in [q for q in sims if q["tilt"] == 0]:
        s = np.asarray(q["score"]) / max(q["score"])
        ax[0].plot(q["c10"], y0 + s, color=tcol[int(q["t"])], lw=1.3)
        ax[0].plot([q["mid_true"]] * 2, [y0, y0 + 1], color="red", lw=1.5)
        ax[0].plot(q["ad"], y0 + 1.02, "v", color="black", ms=5)
        ax[0].text(510, y0 + 0.3, f"t {q['t']:.0f}, entr. {q['entrance']:+.0f}", fontsize=7)
        y0 += 1.15
    ax[0].set_xlim(-310, 640)
    ax[0].set_yticks([])
    ax[0].set_xlabel("C10 [Å]")
    ax[0].set_title("(a) Sobel score vs C10, simulated Si [110], tilt 0\nred: true mid-plane C10; ▼: AD fit (current)",
                    fontsize=9, loc="left")
    names = {"ad": "AD fit (line-search max)", "top2_mid": "midpoint of 2 highest peaks", "centroid": "centroid > 30 %"}
    for j, (key, lab) in enumerate(names.items()):
        for q in sims:
            ax[1].plot(q["t"] + (j - 1) * 18, q[key] - q["mid_true"], "o^s"[j], color=cmap(0.15 + 0.35 * j),
                       mfc="none" if q["tilt"] else cmap(0.15 + 0.35 * j), ms=7, label=lab if q is sims[0] else None)
    ax[1].axhline(0, color="#888", lw=0.8)
    ax[1].set_xlabel("thickness [Å]")
    ax[1].set_ylabel("readout - true mid-plane C10 [Å]")
    ax[1].set_title("(b) Readout error (filled: tilt 0; open: tilt 10-20 mrad)", fontsize=9, loc="left")
    ax[1].legend(fontsize=8)
    y0 = 0
    for q in real:
        s = np.asarray(q["score"]) / max(q["score"])
        ax[2].plot(q["c10"], y0 + s, color="black", lw=1.2)
        ax[2].plot(q["ad"], y0 + 1.02, "v", color="black", ms=5)
        ax[2].text(510, y0 + 0.3, q["key"], fontsize=8)
        y0 += 1.15
    ax[2].set_xlim(-310, 600)
    ax[2].set_yticks([])
    ax[2].set_xlabel("C10 [Å]")
    ax[2].set_title("(c) Real datasets (▼: AD fit)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)
    summ = {}
    for t in sorted({q["t"] for q in sims}):
        g = [q for q in sims if q["t"] == t]
        summ[str(int(t))] = {k: float(np.sqrt(np.mean([(q[k] - q["mid_true"]) ** 2 for q in g]))) for k in names}
        print(f"t {t:4.0f} ({len(g)} sims) rms error: " + "  ".join(f"{k} {v:4.0f} A" for k, v in summ[str(int(t))].items()))
    json.dump({"rms_by_thickness": summ, "sims": [{k: v for k, v in q.items() if k not in ("c10", "score")} for q in sims],
               "real": [{k: v for k, v in q.items() if k not in ("c10", "score")} for q in real]}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
