"""Exploratory: how the PACBED changes with tilt, thickness and probe aberrations (C10, C12, C21, C23), round 9.

On the experimental detector grid of a session dataset (crop, mrad/px, blur), Si [110] static, at a base tilt and
thickness:

  A. sensitivity: BOTT's loss (bo.reduction / bo.loss of the config) of each perturbed pattern against the base
     pattern, for each parameter on its own, against its magnitude; difference maps at chosen magnitudes;
  B. coupling: the loss landscape around the truth over (tilt_y, tilt_x) with the thickness profiled at each tilt
     (best thickness and loss), and over (tilt, thickness) along each tilt axis;
  C. control: part A's aberrations for a single probe position (scan step 10 A: no position average), a CBED;
  P. frozen phonons (n configurations, sigma 0.1 A): part A's aberrations with TDS, which breaks strict periodicity.

Part A on the exact engine shows the position-averaged PACBED of a periodic crystal does not depend on the probe
aberrations (to float32 rounding): averaging over a unit cell of positions removes the interference between incident
partial waves except where they differ by a reciprocal lattice vector, PACBED(k) = sum_g |A(k-g)|^2 |T_g(k-g)|^2, which
holds only the aperture amplitude |A|, not the aberration phase. A simulator window breaks the periodicity and leaves a
small residual. Part B (aberrated targets fitted without aberrations, `--parts T`) is kept for completeness.

abTEM symbols (Krivanek): C10 defocus (abTEM defocus = -C10), C12 / phi12 two-fold astigmatism, C21 / phi21 axial
coma, C23 / phi23 three-fold astigmatism; lengths in A, angles in rad.

    python scripts/synthetic/pacbed_sensitivity.py --config configs/si_1758.yaml --thickness 250 \
        --tilt 2.1 4.8 --theta 93.9 --out sens_250.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SCANS = {                                   # part A: magnitudes per parameter (A, or mrad for tilt)
    "tilt_y": [-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0],
    "tilt_x": [-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0],
    "thickness": [-50.0, -25.0, -10.0, 10.0, 25.0, 50.0],
    "C10": [-200.0, -100.0, -50.0, -25.0, 25.0, 50.0, 100.0, 200.0],
    "C12": [10.0, 25.0, 50.0, 100.0, 200.0],
    "C21": [250.0, 500.0, 1000.0, 2000.0, 4000.0],
    "C23": [250.0, 500.0, 1000.0, 2000.0, 4000.0],
}
MAPS = {"tilt_y": 1.0, "thickness": 25.0, "C10": 100.0, "C12": 50.0, "C21": 1000.0, "C23": 1000.0}
TRADE = [                                   # part B: aberrated targets fitted with the aberration-free model
    {"C10": -200.0}, {"C10": -100.0}, {"C10": 100.0}, {"C10": 200.0},
    {"C12": 50.0, "phi12": 0.0}, {"C12": 100.0, "phi12": 0.0}, {"C12": 100.0, "phi12": np.pi / 4},
    {"C21": 500.0, "phi21": 0.0}, {"C21": 1000.0, "phi21": 0.0}, {"C21": 2000.0, "phi21": 0.0},
    {"C21": 1000.0, "phi21": np.pi / 2}, {"C21": 4000.0, "phi21": 0.0},
    {"C23": 1000.0, "phi23": 0.0}, {"C23": 2000.0, "phi23": 0.0},
]


class Model:
    def __init__(self, config, t_max, theta, window, extra=()):
        from bott.config import load_config
        from bott.pipeline import Problem
        o = [f"simulation.thickness.max_A={t_max}", f"bo.params.thickness_A=[20,{t_max}]", "bo.tilt_init=none",
             "bo.thickness_init=none", f"calibration.inplane_rotation_deg={theta}", "bo.params.inplane_rotation_deg=null",
             "simulation.engine=cupy", f"simulation.window_px={window}", "simulation.thickness.every_n_slices=1", *extra]
        self.pr = Problem(load_config(config, o))
        self.theta, self.t_max = theta, t_max
        b = self.pr.cfg["bo"]
        self.loss_kw = (b["reduction"], b["loss"], b["tile_scale"])

    def set_aberrations(self, ab):
        sim = self.pr.fm.sim
        ab = dict(ab or {})
        sim.sm["defocus_A"] = -float(ab.pop("C10", 0.0))
        sim.sm["aberrations"] = ab
        for eng in (sim._fast, sim._exact):
            if eng is not None:
                eng._probe.clear()
        self.pr.fm._cache.clear()

    def stack(self, ty, tx):
        return self.pr.fm.stack(ty, tx, self.theta, t_stop=self.t_max)

    def pattern(self, ty, tx, t):
        return self.pr.fm.pattern(t, ty, tx, self.theta)

    def objective(self, target):
        from bott.bo import Objective
        return Objective(np.asarray(target), *self.loss_kw)

    @staticmethod
    def loss(obj, P):
        import torch
        P = np.asarray(P)
        return obj.pixel_loss(torch.as_tensor(P if P.ndim == 3 else P[None])).squeeze(-1).numpy()


def fit_tilt(m, obj, c, half, n):
    """Best tilt on an n x n grid of +-half about c, thickness profiled: (loss, tilt, thickness)."""
    best = (np.inf, None, None)
    for dy in np.linspace(-half, half, n):
        for dx in np.linspace(-half, half, n):
            P, t = m.stack(c[0] + dy, c[1] + dx)
            l = Model.loss(obj, P)
            i = int(np.argmin(l))
            if l[i] < best[0]:
                best = (float(l[i]), (float(c[0] + dy), float(c[1] + dx)), float(t[i]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--thickness", type=float, required=True)
    ap.add_argument("--tilt", type=float, nargs=2, default=[2.1, 4.8])
    ap.add_argument("--theta", type=float, default=93.9)
    ap.add_argument("--window", default="auto")
    ap.add_argument("--parts", default="ABCP")
    ap.add_argument("--phonon-configs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = a.thickness
    m = Model(a.config, t0 + 100.0, a.theta, a.window)
    ty, tx = a.tilt
    base = m.pattern(ty, tx, t0)
    obj = m.objective(base)
    out = {"meta": json.dumps({"config": a.config, "thickness_A": t0, "tilt": a.tilt, "theta": a.theta,
                               "window_px": m.pr.fm.sim.window_px(), "blur_sigma_px": m.pr.fm.det.sigma,
                               "scans": SCANS, "maps": MAPS}), "base": base}
    tt = time.time()
    if "A" in a.parts:
        for name, vals in SCANS.items():
            ls = []
            for v in vals:
                if name in ("tilt_y", "tilt_x"):
                    m.set_aberrations({})
                    P = m.pattern(ty + (v if name == "tilt_y" else 0), tx + (v if name == "tilt_x" else 0), t0)
                elif name == "thickness":
                    m.set_aberrations({})
                    P = m.pattern(ty, tx, t0 + v)
                else:
                    m.set_aberrations({name: v})
                    P = m.pattern(ty, tx, t0)
                ls.append(float(Model.loss(obj, P)[0]))
                if MAPS.get(name) == v:
                    out[f"map_{name}"] = P - base
            out[f"loss_{name}"] = np.array([vals, ls])
            print(f"A {name}: " + "  ".join(f"{v:g}:{l:.4f}" for v, l in zip(vals, ls)), flush=True)
        m.set_aberrations({})
    ab_set = [("C10", 200.0), ("C10", -200.0), ("C12", 200.0), ("C21", 4000.0), ("C23", 4000.0)]

    def aberration_losses(model, tag):
        b0 = model.pattern(ty, tx, t0)
        o0 = model.objective(b0)
        res = []
        for k, v in ab_set:
            model.set_aberrations({k: v})
            res.append(float(Model.loss(o0, model.pattern(ty, tx, t0))[0]))
        model.set_aberrations({})
        # the scale: a 0.25 mrad tilt step on the same model
        ref = float(Model.loss(o0, model.pattern(ty + 0.25, tx, t0))[0])
        out[f"{tag}_aberrations"] = json.dumps({"set": ab_set, "loss": res, "loss_tilt_0p25": ref})
        print(f"{tag}: " + "  ".join(f"{k}={v:g}:{l:.2e}" for (k, v), l in zip(ab_set, res)) + f"  | tilt 0.25 mrad {ref:.2e}",
              flush=True)

    if "B" in a.parts:
        off = np.linspace(-2.0, 2.0, 9)
        Lmin, Tbest = np.zeros((9, 9)), np.zeros((9, 9))
        for i, dy in enumerate(off):
            for j, dx in enumerate(off):
                P, t = m.stack(ty + dy, tx + dx)
                l = Model.loss(obj, P)
                k = int(np.argmin(l))
                Lmin[i, j], Tbest[i, j] = l[k], t[k]
                if j == 4:
                    out.setdefault("_ty_t", []).append(l)
                if i == 4:
                    out.setdefault("_tx_t", []).append(l)
        out.update(B_offsets=off, B_loss_min=Lmin, B_t_best=Tbest, B_thickness=t,
                   B_loss_ty_t=np.array(out.pop("_ty_t")), B_loss_tx_t=np.array(out.pop("_tx_t")))
        print(f"B: thickness at best over tilt offsets: tilt_y -2..2 -> {Tbest[:, 4].round(0).tolist()}, "
              f"tilt_x -2..2 -> {Tbest[4, :].round(0).tolist()}", flush=True)
    if "C" in a.parts:
        mc = Model(a.config, t0 + 100.0, a.theta, a.window, extra=["simulation.scan.step_A=10"])
        aberration_losses(mc, "C")
        del mc
    if "P" in a.parts:
        mp = Model(a.config, t0 + 100.0, a.theta, a.window, extra=[
            "specimen.frozen_phonons.enabled=true", f"specimen.frozen_phonons.n_configs={a.phonon_configs}",
            "specimen.frozen_phonons.sigmas=0.1"])
        aberration_losses(mp, "P")
        del mp
    if "T" in a.parts:
        rows = []
        for ab in TRADE:
            m.set_aberrations(ab)
            target = m.pattern(ty, tx, t0)
            m.set_aberrations({})
            o2 = m.objective(target)
            l0 = float(Model.loss(o2, base)[0])                         # the unaberrated truth's loss
            l1, c1, t1 = fit_tilt(m, o2, (ty, tx), 3.0, 7)              # 1 mrad grid
            l2, c2, t2 = fit_tilt(m, o2, c1, 0.75, 7)                   # 0.25 mrad grid
            r = {"aberration": {k: float(v) for k, v in ab.items()}, "loss_at_truth": l0, "loss_fit": l2,
                 "tilt_fit": c2, "thickness_fit": t2, "tilt_bias_mrad": [c2[0] - ty, c2[1] - tx],
                 "tilt_bias_mag_mrad": float(np.hypot(c2[0] - ty, c2[1] - tx)), "thickness_bias_A": t2 - t0}
            rows.append(r)
            print(f"B {r['aberration']}: tilt bias ({r['tilt_bias_mrad'][0]:+.2f}, {r['tilt_bias_mrad'][1]:+.2f}) mrad, "
                  f"thickness bias {r['thickness_bias_A']:+.1f} A, loss {l0:.4f} -> {l2:.4f}", flush=True)
        out["trade"] = json.dumps(rows)
    out["seconds"] = time.time() - tt
    np.savez_compressed(a.out, **out)
    print(a.out, f"{out['seconds']:.0f} s")


if __name__ == "__main__":
    main()
