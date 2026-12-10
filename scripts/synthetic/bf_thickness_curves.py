"""Integrated bright-field intensity against thickness, at several tilts, static and with frozen phonons.

One multislice per (tilt, phonon configuration) gives the whole curve: the exact cupy engine detects the
position-averaged PACBED at every exit plane. For each plane it records

    I_BF(r) = intensity inside a radius r about the optic axis / incident intensity      (radii in mrad)
    total   = intensity inside the simulated max_angle / incident intensity

and keeps PACBEDs on an experiment-like detector grid (detector frame, in-plane rotation theta) every
``pattern_every`` planes, for the tilt-estimator validation. Tilts are given in the detector frame (BOTT/PtyRAD
object tilt); the crystal is tilted by R(-theta) tilt, as in bott.forward.

Frozen phonons: configuration k displaces every atom by normal(0, sigma) along x, y, z with a generator seeded by
(seed, k), so configurations can be split across jobs and averaged afterwards. ``configs=[None]`` = static.

    python scripts/synthetic/bf_thickness_curves.py --out curves_ph0-3.npz --configs 0 1 2 3 --sigma 0.1
    python scripts/synthetic/bf_thickness_curves.py --out curves_static.npz --static
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# detector-frame tilt directions (unit vectors, (tilt_y, tilt_x)): A ~ the 1804-1811 direction, B perpendicular
DIR_A = np.array([-0.9, 0.436]) / np.hypot(-0.9, 0.436)
DIR_B = np.array([0.436, 0.9]) / np.hypot(0.436, 0.9)
MAGS_A = (0, 5, 10, 15, 20, 25, 30, 40)
MAGS_B = (10, 20)


def default_tilts():
    out = [("A", m, *(m * DIR_A)) for m in MAGS_A] + [("B", m, *(m * DIR_B)) for m in MAGS_B]
    return [(d, float(m), round(float(ty), 4), round(float(tx), 4)) for d, m, ty, tx in out]


def sim_config(cif, t_max, sampling, extent, step, device, every_n_slices=1):
    from bott.config import DEFAULTS, deep_merge
    return deep_merge(DEFAULTS, {
        "specimen": {"cif": str(cif), "extent_A": [extent, extent]},
        "simulation": {"energy_eV": 300e3, "semiangle_mrad": 30.0, "lateral_sampling_A": sampling,
                       "grid": "commensurate", "scan": {"mode": "unit_cells", "cells": [1, 1], "step_A": step},
                       "thickness": {"max_A": t_max, "every_n_slices": every_n_slices}, "device": device, "engine": "cupy"}})


def simulate(cif, tilts_det, theta_deg, radii_mrad, configs=(None,), sigma_A=0.1, seed=42, t_max=1200.0,
             sampling=0.068, extent=76.0, max_angle=95.0, device="gpu", step=0.3, det_shape=(128, 128),
             det_mrad_per_px=1.0224, det_center=(64.0, 64.0), pattern_every=5, every_n_slices=1, log=print):
    """Curves for every (configuration, tilt). Returns a dict of numpy arrays (see module docstring)."""
    from bott.conventions import detector_to_crystal_tilt
    from bott.detector import Detector
    from bott.simulation import Simulator
    cfg = sim_config(cif, t_max, sampling, extent, step, device, every_n_slices)
    sim = Simulator(cfg, max_angle)
    det = Detector(det_shape, det_mrad_per_px, det_center, oversample=4)
    base = sim.atoms()
    n = sim.n_slices_for(t_max)
    ibf, total, pats, thick, pthick = [], [], None, None, None
    for k in configs:
        t0 = time.time()
        a = base.copy()
        if k is not None:
            rng = np.random.default_rng([int(seed), int(k)])
            a.positions += rng.normal(0.0, float(sigma_A), a.positions.shape)
            a.wrap()
        sim._potential = sim._build_potential(a).build().compute(progress_bar=False)
        eng = sim.fast_engine()
        eng._T.clear()
        xp = eng.xp
        ib_k, tot_k = [], []
        for j, (ty, tx) in enumerate(tilts_det):
            tyc, txc = detector_to_crystal_tilt(ty, tx, theta_deg)
            arr, t, samp = eng.stack(tyc, txc, n)                      # (planes, ky, kx) crystal frame
            ky = (xp.arange(arr.shape[-2]) - arr.shape[-2] // 2) * samp[0]
            kx = (xp.arange(arr.shape[-1]) - arr.shape[-1] // 2) * samp[1]
            kr = xp.hypot(ky[:, None], kx[None, :])
            ib_k.append(np.stack([_np((arr * (kr <= r)).sum((-2, -1))) for r in radii_mrad], -1))
            tot_k.append(_np(arr.sum((-2, -1))))
            sel = np.arange(0, arr.shape[0], pattern_every)
            P = _np(det.resample(arr[sel], samp, theta_deg)).astype(np.float32)
            if pats is None:
                pats = np.zeros((len(tilts_det),) + P.shape, np.float64)
            pats[j] += P
            thick, pthick = np.asarray(t, float), np.asarray(t, float)[sel]
        ibf.append(np.stack(ib_k))
        total.append(np.stack(tot_k))
        log(f"config {k}: {len(tilts_det)} tilts, {n} slices in {time.time() - t0:.0f} s", flush=True)
    return {"ibf": np.stack(ibf), "total": np.stack(total), "patterns": (pats / len(configs)).astype(np.float32),
            "thickness_A": thick, "pattern_thickness_A": pthick, "radii_mrad": np.asarray(radii_mrad, float),
            "tilts_det": np.asarray(tilts_det, float), "configs": np.asarray([-1 if k is None else k for k in configs]),
            "n_configs": len(configs)}


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--theta", type=float, default=94.0)
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--configs", type=int, nargs="*", default=[])
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t-max", type=float, default=1200.0)
    ap.add_argument("--sampling", type=float, default=0.068)
    ap.add_argument("--radii", type=float, nargs="+", default=[20.0, 25.0, 28.0, 30.0, 32.0, 35.0])
    ap.add_argument("--pattern-every", type=int, default=5)
    a = ap.parse_args()
    tl = default_tilts()
    configs = [None] if a.static else a.configs
    r = simulate(a.cif, [(ty, tx) for _, _, ty, tx in tl], a.theta, a.radii, configs=configs, sigma_A=a.sigma,
                 seed=a.seed, t_max=a.t_max, sampling=a.sampling, pattern_every=a.pattern_every)
    meta = {"tilts": tl, "theta_deg": a.theta, "sigma_A": None if a.static else a.sigma, "seed": a.seed,
            "sampling_A": a.sampling, "t_max_A": a.t_max}
    np.savez_compressed(a.out, meta=json.dumps(meta), **r)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
