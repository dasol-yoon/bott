"""Thickness profile of one dataset at a fixed tilt, static against frozen phonons (round 9: is a thickness that runs
to the top of any range a missing-TDS artifact of the static model?).

    python scripts/synthetic/thickness_profile_phonons.py --config 1857.yaml --tilt 1.52 2.06 --theta 94.64 \
        --t-max 2400 --phonons 8 --out profile_ph8.npz

Full canvas (simulation.window_px null), every exit plane (every_n_slices 1 is not forced: the config's spacing).
Writes thickness_A, loss and the loss of the I_BF estimate's plane; prints the minimum and a coarse table.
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
    ap.add_argument("--t-max", type=float, required=True)
    ap.add_argument("--phonons", type=int, default=0, help="0 = static")
    ap.add_argument("--sigma", type=float, default=0.076, help="u_rms per axis (A); Si room temperature")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bott.config import load_config
    from bott.pipeline import Problem
    ovr = ["simulation.engine=cupy", "simulation.window_px=null", f"simulation.thickness.max_A={a.t_max}",
           f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none", "bo.thickness_init=none"]
    if a.phonons:
        ovr += ["specimen.frozen_phonons.enabled=true", f"specimen.frozen_phonons.n_configs={a.phonons}",
                f"specimen.frozen_phonons.sigmas={a.sigma}"]
    pr = Problem(load_config(a.config, ovr))
    t0 = time.time()
    t, loss = pr.loss_stack(a.tilt[0], a.tilt[1], a.theta, t_stop=a.t_max)
    i = int(np.argmin(loss))
    print(f"{'phonons x' + str(a.phonons) if a.phonons else 'static'}: min loss {loss[i]:.4f} at {t[i]:.0f} A "
          f"({time.time() - t0:.0f} s); sigma {pr.fm.det.sigma:.3f} px")
    print("  ".join(f"{t[np.argmin(abs(t - v))]:.0f}:{loss[np.argmin(abs(t - v))]:.4f}"
                    for v in (200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400) if v <= t[-1] + 1))
    np.savez(a.out, thickness_A=t, loss=loss, tilt=a.tilt, theta=a.theta, phonons=a.phonons, sigma=a.sigma)


if __name__ == "__main__":
    main()
