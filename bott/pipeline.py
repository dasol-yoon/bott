"""Config -> experiment -> forward model -> objective -> BO.  One ``Problem`` per resolved config.

Parameters are always named and always in the detector frame (PtyRAD object-tilt convention, docs/conventions.md):

    thickness_A, tilt_y_mrad, tilt_x_mrad, inplane_rotation_deg

A parameter whose range in ``bo.params`` is null is fixed: thickness cannot be fixed; theta is then
``calibration.inplane_rotation_deg``.  With ``bo.thickness_mode: profile`` the thickness is not a BO dimension:
each evaluation simulates every exit plane in the thickness range and keeps the best one (one simulation per
tilt), so BO searches the tilt (and theta) only.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import torch

from bott.bo import Objective, run_bo
from bott.config import config_hash, dump_config
from bott.experiment import load_experiment
from bott.forward import ForwardModel
from bott.symmetry import theta_period_deg

log = logging.getLogger(__name__)
PARAMS = ("thickness_A", "tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg")


class Problem:
    def __init__(self, cfg, exp=None, forward=None):
        self.cfg = cfg
        self.exp = exp if exp is not None else load_experiment(cfg)
        self.fm = forward if forward is not None else ForwardModel(cfg, self.exp)
        b = cfg["bo"]
        self.target = self.fm.target(self.exp)
        self.objective = Objective(self.target, b["reduction"], b["loss"], b["tile_scale"])
        self.profile = b["thickness_mode"] == "profile"
        p = b["params"]
        self.names = [k for k in PARAMS if p.get(k) is not None and not (self.profile and k == "thickness_A")]
        self.bounds = [tuple(float(v) for v in p[k]) for k in self.names]
        self.t_range = tuple(float(v) for v in p["thickness_A"])
        self.theta0 = float(cfg["calibration"]["inplane_rotation_deg"])
        self.tilt_init = None
        self.manual_init = [list(map(float, m)) for m in b["manual_init"]]
        if b["tilt_init"] != "none":
            self._init_tilt_from_pattern(b["tilt_init"], float(b["tilt_init_halfwidth_mrad"]))
        self.theta_period = theta_period_deg(self.fm.sim.cell, cfg["specimen"]["rotation_symmetry_order"])
        if p.get("inplane_rotation_deg") is not None:
            lo, hi = p["inplane_rotation_deg"]
            if hi - lo > self.theta_period + 1e-9:
                warnings.warn(f"bo.params.inplane_rotation_deg spans {hi - lo:g} deg, more than the symmetry period "
                              f"{self.theta_period:g} deg: the loss has equivalent minima", UserWarning)

    def _init_tilt_from_pattern(self, method, halfwidth):
        """Narrow the tilt bounds to the zone-axis estimate +- halfwidth (kept inside bo.params) and seed BO with it.

        ``auto`` reads the 2-fold symmetry centre (the concentric-arc fit is unstable on real data, round 7) and falls
        back to +- bo.tilt_init_fallback_mrad when the estimate fails the significance gate."""
        from bott.laue import estimate_tilt
        e = self.exp
        R = float(self.cfg["calibration"]["convergence_angle_mrad"]) / e.mrad_per_px
        full = e.full_pattern is not None                     # search beyond the crop: an 80 px crop leaves ~10 px
        img, cen = (e.full_pattern, e.full_center_px) if full else (e.pattern, e.center_px)   # outside the disk
        ty, tx, info = estimate_tilt(img, cen, R, e.mrad_per_px,
                                     method="symmetry" if method == "auto" else method)
        self.tilt_init = {"method": info["method"], "tilt_y_mrad": ty, "tilt_x_mrad": tx, "score": info["best"],
                          "z": info["z"], "edge_steps": info["edge_steps"],
                          "prominence": info["prominence"], "significant": info["significant"], "zone_axis_mrad": info["zone_axis_mrad"],
                          "halfwidth_mrad": halfwidth, "used": False,
                          "pattern": "full" if full else "crop"}
        if method == "auto" and not info["significant"]:
            fb = self.cfg["bo"]["tilt_init_fallback_mrad"]
            if fb is not None:
                for k in ("tilt_y_mrad", "tilt_x_mrad"):
                    if k in self.names:
                        i = self.names.index(k)
                        self.bounds[i] = (max(self.bounds[i][0], -float(fb)), min(self.bounds[i][1], float(fb)))
            self.tilt_init["bounds"] = [list(b) for b in self.bounds]
            log.info(f"tilt init: no zone-axis centre (z = {info['z']:.1f}, edge {info['edge_steps']}, "
                     f"prominence {info['prominence']:.2f}); tilt bounds {self.bounds}")
            return
        self.tilt_init["used"] = True
        est = {"tilt_y_mrad": ty, "tilt_x_mrad": tx}
        for k, v in est.items():
            if k not in self.names:
                continue
            i = self.names.index(k)
            lo, hi = self.bounds[i]
            w = min(halfwidth, (hi - lo) / 2)
            c = min(max(v, lo + w), hi - w)                   # the window stays inside the configured range
            self.bounds[i] = (c - w, c + w)
        x0 = [min(max(est.get(k, self.theta0 if k == "inplane_rotation_deg" else 0.0), lo), hi)
              for k, (lo, hi) in zip(self.names, self.bounds)]
        self.manual_init = [x0] + self.manual_init
        self.tilt_init["bounds"] = [list(b) for b in self.bounds]
        log.info(f"tilt init ({method}): ({ty:+.2f}, {tx:+.2f}) mrad -> bounds {self.bounds}")

    def full_params(self, x):
        d = dict(zip(self.names, [float(v) for v in x]))
        d.setdefault("inplane_rotation_deg", self.theta0)
        return d

    def evaluate(self, x):
        d = self.full_params(x)
        ty, tx, th = d["tilt_y_mrad"], d["tilt_x_mrad"], d["inplane_rotation_deg"]
        if not self.profile:
            return self.fm.pattern(d["thickness_A"], ty, tx, th), {"inplane_rotation_deg": th}
        P, t = self.fm.stack(ty, tx, th, t_stop=self.t_range[1])
        sel = np.flatnonzero((t >= self.t_range[0] - 1e-9) & (t <= self.t_range[1] + 1e-9))
        loss = self.objective.pixel_loss(torch.as_tensor(P[sel])).squeeze(-1).numpy()
        i = sel[int(np.argmin(loss))]
        return P[i], {"thickness_A": float(t[i]), "inplane_rotation_deg": th,
                      "profile": np.stack([t[sel], loss]).astype(np.float32)}

    def loss_at(self, thickness, tilt_y, tilt_x, theta=None):
        th = self.theta0 if theta is None else theta
        P = self.fm.pattern(thickness, tilt_y, tilt_x, th)
        return float(self.objective.pixel_loss(torch.as_tensor(P[None])).squeeze())

    def loss_stack(self, tilt_y, tilt_x, theta=None, t_stop=None):
        """Pixel loss at every exit plane for one tilt: (thickness (n,), loss (n,))."""
        th = self.theta0 if theta is None else theta
        P, t = self.fm.stack(tilt_y, tilt_x, th, t_stop=t_stop)
        return t, self.objective.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()


def run_dir(cfg) -> Path:
    """<output.dir>/<name>/<hash of everything but algo/trial/device/max_iter/output>/<algo>[_profile].

    max_iter is left out so that a larger budget resumes (extends) an existing run."""
    h = config_hash({**cfg, "bo": {k: v for k, v in cfg["bo"].items() if k not in ("algo", "trial", "device", "max_iter")}},
                    sections=("experiment", "calibration", "specimen", "simulation", "postprocess", "bo"))
    tag = cfg["bo"]["algo"] + ("_profile" if cfg["bo"]["thickness_mode"] == "profile" else "")
    return Path(cfg["output"]["dir"]) / cfg["name"] / h / tag


def run(cfg, problem=None):
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    trial = int(cfg["bo"]["trial"])
    dump_config(cfg, out / f"trial_{trial}.config.yaml")
    pr = problem if problem is not None else Problem(cfg)
    b = cfg["bo"]
    log.info(f"BO {b['algo']} trial {trial}: params {pr.names} bounds {pr.bounds} -> {out}")
    meta = {"names": pr.names, "bounds": pr.bounds, "theta0": pr.theta0, "theta_period_deg": pr.theta_period,
            "profile": pr.profile, "t_range": pr.t_range, "exp_info": pr.exp.info, "mrad_per_px": pr.exp.mrad_per_px,
            "blur_sigma_px": pr.fm.det.sigma, "tilt_init": pr.tilt_init, "config": cfg}
    res = run_bo(pr.evaluate, pr.names, pr.bounds, pr.objective, algo=b["algo"], trial=trial, n_init=b["n_init"],
                 max_iter=b["max_iter"], eicf=b["eicf"], fixed_noise=b["gp"]["fixed_noise"],
                 manual_init=pr.manual_init, checkpoint=out / f"trial_{trial}.pt", device=b["device"],
                 extra_meta=meta)
    best = res.best()
    best = {**pr.full_params([best[k] for k in pr.names]), **{k: v for k, v in best.items() if k != "profile"}}
    # polish: one simulation to the top of the thickness range at the best tilt gives the loss at every exit plane
    t, loss = pr.loss_stack(best["tilt_y_mrad"], best["tilt_x_mrad"], best["inplane_rotation_deg"], t_stop=pr.t_range[1])
    sel = (t >= pr.t_range[0] - 1e-9) & (t <= pr.t_range[1] + 1e-9)
    i = int(np.argmin(np.where(sel, loss, np.inf)))
    best.update(thickness_polished_A=float(t[i]), loss_polished=float(loss[i]))
    np.savez(out / f"trial_{trial}_thickness_curve.npz", thickness_A=t[sel], loss=loss[sel])
    log.info(f"best: {best}")
    if cfg["output"]["save_patterns"]:
        x = [best[k] for k in pr.names]
        img, _ = pr.evaluate(x)
        np.savez(out / f"trial_{trial}_best.npz", sim=img, target=pr.target, **{k: v for k, v in best.items()
                                                                                if np.isscalar(v)})
    return res, best, out
