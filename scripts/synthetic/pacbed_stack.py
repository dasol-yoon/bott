"""Uncropped frozen-phonon PACBEDs against thickness at one tilt, kept for later analysis.

Saves every --every-th exit plane out to the anti-aliasing cutoff (2/3 k_max, set by --sampling), position-averaged
over one unit cell and averaged over the phonon configurations, as a fraction of the incident beam per k-pixel (plane 0
sums to 1). Crystal frame. Configurations can be split over GPUs and averaged (the files' n_configs are the weights).

    python scripts/synthetic/pacbed_stack.py --configs 0 1 2 3 --out si110_tilt0_a.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/synthetic"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, nargs=2, default=[0.0, 0.0], help="crystal-frame tilt (y, x), mrad")
    ap.add_argument("--t-max", type=float, default=2000.0)
    ap.add_argument("--configs", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--sigma", type=float, default=0.076, help="u_rms per axis (A); Si at room temperature")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sampling", type=float, default=0.04)
    ap.add_argument("--max-angle", type=float, default=164.0, help="keep out to here (mrad); <= the cutoff")
    ap.add_argument("--extent", type=float, default=46.0)
    ap.add_argument("--every", type=int, default=4, help="exit plane every n slices")
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bf_thickness_curves import _np, sim_config
    from bott.simulation import Simulator
    sim = Simulator(sim_config(a.cif, a.t_max, a.sampling, a.extent, 0.3, "gpu", a.every), a.max_angle)
    base, n = sim.atoms(), sim.n_slices_for(a.t_max)
    acc = None
    for k in a.configs:
        t0 = time.time()
        at = base.copy()
        at.positions += np.random.default_rng([a.seed, k]).normal(0.0, a.sigma, at.positions.shape)
        at.wrap()
        sim._potential = sim._build_potential(at).build().compute(progress_bar=False)
        eng = sim.fast_engine()
        eng._T.clear()
        arr, t, samp = eng.stack(a.tilt[0], a.tilt[1], n)
        P = _np(arr).astype(np.float64)
        del arr
        P /= P[0].sum()
        acc = P if acc is None else acc + P
        print(f"config {k}: {P.shape} to {t[-1]:.0f} A in {time.time() - t0:.0f} s; kept at t_max {P[-1].sum():.4f}", flush=True)
    np.savez(a.out, patterns=(acc / len(a.configs)).astype(np.float32), thickness_A=np.asarray(t, float),
             sampling_mrad=np.asarray(samp, float), n_configs=len(a.configs), meta=json.dumps(vars(a)))
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
