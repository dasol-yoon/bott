"""Best-so-far loss vs number of evaluations, per algorithm (median and range over trials).

    python scripts/analysis/plot_convergence.py RUN_DIR [RUN_DIR ...] --out conv.png [--truth ty tx t theta]

Each RUN_DIR holds trial_*.pt of one algorithm (bott.pipeline.run_dir). A second panel shows the parameter error
of the best point when --truth is given (thickness in Å/10, tilts in mrad, theta in degrees).
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from _style import SERIES, plt, setup  # noqa: E402


def load(d):
    out = []
    for f in sorted(glob.glob(str(Path(d) / "trial_*.pt"))):
        r = torch.load(f, weights_only=False)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", type=float, nargs=4, default=None, metavar=("T", "TY", "TX", "THETA"))
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    setup()
    ncol = 2 if a.truth else 1
    fig, axs = plt.subplots(1, ncol, figsize=(5.2 * ncol, 3.6), constrained_layout=True, squeeze=False)
    rows = []
    for i, d in enumerate(a.dirs):
        runs = load(d)
        if not runs:
            continue
        lab = (a.labels[i] if a.labels and i < len(a.labels) else Path(d).name) + f" (n={len(runs)})"
        n = min(r["result"].pixel_loss.shape[0] for r in runs)
        best = np.stack([np.minimum.accumulate(r["result"].pixel_loss[:n, 0].numpy()) for r in runs])
        x = np.arange(1, n + 1)
        col = SERIES[i % len(SERIES)]
        axs[0, 0].plot(x, np.median(best, 0), color=col, label=lab)
        if len(runs) > 1:
            axs[0, 0].fill_between(x, best.min(0), best.max(0), color=col, alpha=0.15, lw=0)
        if a.truth:
            err = []
            for r in runs:
                res = r["result"]
                pl = res.pixel_loss[:, 0].numpy()
                e = []
                for k in range(n):
                    j = int(np.argmin(pl[: k + 1]))
                    p = {**{"inplane_rotation_deg": r["meta"]["theta0"]}, **dict(zip(res.names, res.X[j].tolist())),
                         **{kk: v for kk, v in res.infos[j].items() if kk == "thickness_A"}}
                    e.append(np.hypot(p["tilt_y_mrad"] - a.truth[1], p["tilt_x_mrad"] - a.truth[2]))
                err.append(e)
            err = np.array(err)
            axs[0, 1].plot(x, np.median(err, 0), color=col, label=lab)
            if len(runs) > 1:
                axs[0, 1].fill_between(x, err.min(0), err.max(0), color=col, alpha=0.15, lw=0)
        fin = [r["result"].best() for r in runs]
        rows.append((lab, fin))
    axs[0, 0].set_yscale("log")
    axs[0, 0].set_xlabel("evaluations")
    axs[0, 0].set_ylabel("best loss so far")
    axs[0, 0].legend(fontsize=7)
    if a.truth:
        axs[0, 1].set_yscale("log")
        axs[0, 1].set_xlabel("evaluations")
        axs[0, 1].set_ylabel("|tilt error| of best point (mrad)")
    fig.suptitle(a.title, fontsize=10)
    fig.savefig(a.out)
    for lab, fin in rows:
        print(lab)
        for b in fin:
            print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items() if k != "profile"})
    print("->", a.out)


if __name__ == "__main__":
    main()
