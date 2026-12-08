"""Experiment vs simulation at given parameters (or at the best point of a BO run).

    python scripts/analysis/compare_patterns.py --config configs/si_1758.yaml --params 228 -0.1 2.4 93.2 --out f.png
    python scripts/analysis/compare_patterns.py --run ~/scratch/bott-runs/si_1758/<hash>/EICF/trial_0.pt --out f.png

Panels: target, simulation (each relative to its own inner-disk mean, shared window), difference (diverging, symmetric), and profiles along the
row and column through the optical axis. Prints the normalised misfit R = sum((sim - exp)^2) / sum(exp^2).
Several --params sets (each 4 numbers: t, tilt_y, tilt_x, theta) are drawn as extra rows.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from _style import DIV, SERIES, TEXT2, plt, setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--run")
    ap.add_argument("--params", type=float, nargs=4, action="append", metavar=("T", "TY", "TX", "THETA"))
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    setup()
    from bott.config import load_config
    from bott.pipeline import Problem
    sets, labels = [], []
    if a.run:
        r = torch.load(a.run, weights_only=False)
        cfg = r["meta"]["config"]
        res = r["result"]
        b = res.best()
        full = {"inplane_rotation_deg": r["meta"]["theta0"], **{k: b[k] for k in res.names},
                **{k: v for k, v in b.items() if k == "thickness_A"}}
        sets.append([full["thickness_A"], full["tilt_y_mrad"], full["tilt_x_mrad"], full["inplane_rotation_deg"]])
        labels.append(f"{r['algo']} best")
    else:
        cfg = load_config(a.config, a.set)
    for p in a.params or []:
        sets.append(p)
    labels += (a.labels or [])[: len(a.params or [])]
    labels += [f"set {i}" for i in range(len(labels), len(sets))]
    pr = Problem(cfg)
    E = pr.target
    c = pr.exp.center_px
    n = len(sets)
    fig, axs = plt.subplots(n, 4, figsize=(12, 3.0 * n), constrained_layout=True, squeeze=False)
    # window the display on the bright-field disk interior so its (weak) contrast is visible
    rr = np.hypot(*(np.indices(E.shape) - np.asarray(pr.exp.center_px, float)[:, None, None]))
    disk = rr < 0.8 * np.sqrt((E > 0.5 * E.max()).sum() / np.pi)  # inner 80 % of the bright-field disk
    sims = [pr.fm.pattern(*p) for p in sets]
    # image panels show relative contrast: each divided by its own inner-disk mean, one shared +/- window.
    # The absolute intensity offset between sim and target is shown by the difference panel and the profiles.
    rel = lambda X: X / X[disk].mean()  # noqa: E731
    w = max(np.percentile(np.abs(rel(X)[disk] - 1), 99) for X in [E, *sims])
    vmin, vmax = 1 - w, 1 + w
    out = []
    for row, (p, lab, S) in enumerate(zip(sets, labels, sims)):
        R = float(((S - E) ** 2).sum() / (E ** 2).sum())
        loss = float(pr.objective.pixel_loss(torch.as_tensor(S[None])).squeeze())
        out.append((lab, p, R, loss))
        ax = axs[row]
        ax[0].imshow(rel(E), cmap="gray", vmin=vmin, vmax=vmax)
        ax[0].set_title(f"target / inner-disk mean (±{100 * w:.0f} %)", fontsize=8.5)
        ax[1].imshow(rel(S), cmap="gray", vmin=vmin, vmax=vmax)
        ax[1].set_title(f"{lab}: t={p[0]:.0f} Å, tilt=({p[1]:+.2f}, {p[2]:+.2f}), θ={p[3]:.1f}°", fontsize=8.5)
        dm = np.percentile(np.abs(S - E), 99.5)
        im = ax[2].imshow(S - E, cmap=DIV, vmin=-dm, vmax=dm)
        ax[2].set_title(f"sim − target   R = {R:.4f}, loss = {loss:.4g}", fontsize=8.5)
        fig.colorbar(im, ax=ax[2], shrink=0.8)
        for k in range(3):
            ax[k].plot(c[1], c[0], "+", color=SERIES[3], ms=8)
            ax[k].set_xticks([]); ax[k].set_yticks([])
        i0, j0 = int(round(c[0])), int(round(c[1]))
        ax[3].plot(E[i0], color=TEXT2, lw=2, label="target, row through axis")
        ax[3].plot(S[i0], color=SERIES[0], lw=1.5, label="sim, row")
        ax[3].plot(E[:, j0] + E.max() * 0.6, color=TEXT2, lw=2, ls="--", label="target, column (offset)")
        ax[3].plot(S[:, j0] + E.max() * 0.6, color=SERIES[1], lw=1.5, label="sim, column (offset)")
        ax[3].set_xlabel("pixel")
        ax[3].legend(fontsize=6.5, loc="lower center", frameon=False)
    fig.suptitle(a.title or cfg["name"], fontsize=10)
    fig.savefig(a.out)
    for lab, p, R, loss in out:
        print(f"{lab}: t {p[0]:.1f} tilt ({p[1]:+.3f}, {p[2]:+.3f}) theta {p[3]:.2f}  R {R:.5f}  loss {loss:.5g}")
    print("->", a.out)


if __name__ == "__main__":
    main()
