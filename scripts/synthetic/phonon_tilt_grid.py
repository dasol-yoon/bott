"""Tilt grid with frozen phonons and the full thickness curve at every point (round 9: which thickness branch?).

On thick datasets the frozen-phonon thickness profile at the static BOTT tilt has two near-equal minima (~700 and
~1400 A). The tilt came from the static model, so each branch is compared at its own best tilt: an n x n grid of
+-half mrad about the given tilt, the loss at every exit plane to t_max at each point.

    python scripts/synthetic/phonon_tilt_grid.py --config 1859.yaml --tilt 8.82 2.84 --theta 94.13 --t-max 2400 \
        --half 0.5 --n 3 --phonons 4 --split 1000 --out 1859_grid.npz

Prints, per branch (thickness below / above --split), the best loss and where.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tilt", type=float, nargs=2, required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--t-max", type=float, default=2400.0)
    ap.add_argument("--half", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--phonons", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.076)
    ap.add_argument("--split", type=float, default=1000.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bott.config import load_config
    from bott.pipeline import Problem
    ovr = ["simulation.engine=cupy", "simulation.window_px=null", f"simulation.thickness.max_A={a.t_max}",
           f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none", "bo.thickness_init=none",
           "specimen.frozen_phonons.enabled=true", f"specimen.frozen_phonons.n_configs={a.phonons}",
           f"specimen.frozen_phonons.sigmas={a.sigma}"]
    pr = Problem(load_config(a.config, ovr))
    off = np.linspace(-a.half, a.half, a.n)
    L, t = None, None
    t0 = time.time()
    for i, dy in enumerate(off):
        for j, dx in enumerate(off):
            t, loss = pr.loss_stack(a.tilt[0] + dy, a.tilt[1] + dx, a.theta, t_stop=a.t_max)
            if L is None:
                L = np.zeros((a.n, a.n, len(t)))
            L[i, j] = loss
            print(f"  ({dy:+.2f}, {dx:+.2f}): min {loss.min():.4f} at {t[np.argmin(loss)]:.0f} A  [{time.time() - t0:.0f} s]",
                  flush=True)
    for lab, sel in (("thin", t < a.split), ("thick", t >= a.split)):
        if not sel.any():
            continue
        sub = np.where(sel[None, None, :], L, np.inf)
        k = np.unravel_index(np.argmin(sub), sub.shape)
        edge = k[0] in (0, a.n - 1) or k[1] in (0, a.n - 1)
        print(f"{lab} branch: loss {sub[k]:.4f} at {t[k[2]]:.0f} A, tilt offset ({off[k[0]]:+.2f}, {off[k[1]]:+.2f})"
              + (" [grid edge]" if edge else ""), flush=True)
    np.savez(a.out, offsets=off, thickness_A=t, loss=L, tilt=a.tilt, theta=a.theta, phonons=a.phonons, split=a.split)


if __name__ == "__main__":
    main()
