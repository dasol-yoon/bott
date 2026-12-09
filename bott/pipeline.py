"""Config -> experiment -> forward model -> objective -> BO.  One ``Problem`` per resolved config.

Parameters are always named and always in the detector frame (PtyRAD object-tilt convention, docs/conventions.md):

    thickness_A, tilt_y_mrad, tilt_x_mrad, inplane_rotation_deg

A parameter whose range in ``bo.params`` is null is fixed: thickness cannot be fixed; theta is then
``calibration.inplane_rotation_deg``.  With ``bo.thickness_mode: profile`` the thickness is not a BO dimension:
each evaluation simulates every exit plane in the thickness range and keeps the best one (one simulation per
tilt), so BO searches the tilt (and theta) only.
"""
from __future__ import annotations

import copy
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
        self.cfg = cfg = copy.deepcopy(cfg)           # thickness_init narrows bo.params and simulation.thickness here
        self.exp = exp if exp is not None else load_experiment(cfg)
        b = cfg["bo"]
        self.tilt_init = None
        self.thickness_init = None
        decision = None
        if b["tilt_init"] == "bfdf" or b["thickness_init"] == "ibf":
            from bott.initial_guess import tilt_decision
            est = self._tilt_estimates()
            decision = {**tilt_decision(est, float(b["tilt_init_agree_mrad"])),
                        "estimates": {k: [float(v[0]), float(v[1])] for k, v in est.items()}}
        if b["thickness_init"] == "ibf":
            self._init_thickness_from_ibf(decision)
        self.fm = forward if forward is not None else ForwardModel(cfg, self.exp)
        self.target = self.fm.target(self.exp)
        self.objective = Objective(self.target, b["reduction"], b["loss"], b["tile_scale"])
        self._objective_exact = None
        self.profile = b["thickness_mode"] == "profile"
        p = b["params"]
        self.names = [k for k in PARAMS if p.get(k) is not None and not (self.profile and k == "thickness_A")]
        self.bounds = [tuple(float(v) for v in p[k]) for k in self.names]
        self.t_range = tuple(float(v) for v in p["thickness_A"])
        self.theta0 = float(cfg["calibration"]["inplane_rotation_deg"])
        self.manual_init = [list(map(float, m)) for m in b["manual_init"]]
        if b["tilt_init"] == "bfdf":
            self._init_tilt_bfdf(decision, float(b["tilt_init_halfwidth_mrad"]))
        elif b["tilt_init"] != "none":
            self._init_tilt_from_pattern(b["tilt_init"], float(b["tilt_init_halfwidth_mrad"]))
        self.theta_period = theta_period_deg(self.fm.sim.cell, cfg["specimen"]["rotation_symmetry_order"])
        if p.get("inplane_rotation_deg") is not None:
            lo, hi = p["inplane_rotation_deg"]
            if hi - lo > self.theta_period + 1e-9:
                warnings.warn(f"bo.params.inplane_rotation_deg spans {hi - lo:g} deg, more than the symmetry period "
                              f"{self.theta_period:g} deg: the loss has equivalent minima", UserWarning)

    # -- round-8 initial guesses (bott/initial_guess.py) ------------------------------------------------------------
    def _tilt_estimates(self):
        """Zone-axis estimates from the experimental pattern alone, in screening order: {name: (tilt_y, tilt_x)} mrad.

        bf_dip: TDS absorption dip in the BF disk (needs the vacuum). df_twofold: 2-fold centre of the dark field.
        twofold_z / twofold: 2-fold centre of the whole pattern (significance norm; round-7 default)."""
        from bott import laue, zone_axis
        e = self.exp
        R = float(self.cfg["calibration"]["convergence_angle_mrad"]) / e.mrad_per_px
        full = e.full_pattern is not None
        img, cen = (e.full_pattern, e.full_center_px) if full else (e.pattern, e.center_px)
        out = {}
        if e.vacuum is not None:
            pos, _ = zone_axis.bf_dip(e.pattern, e.vacuum, e.center_px, R)
            out["bf_dip"] = tuple(float(v) for v in laue.SIGN * np.asarray(pos) * e.mrad_per_px)
        pos, _ = zone_axis.df_twofold(img, cen, R)
        out["df_twofold"] = tuple(float(v) for v in laue.SIGN * np.asarray(pos) * e.mrad_per_px)
        ty, tx, _ = laue.estimate_tilt(img, cen, R, e.mrad_per_px, method="symmetry", norm="z", min_overlap=0.1,
                                       search_mrad=50.0)
        out["twofold_z"] = (float(ty), float(tx))
        ty, tx, _ = laue.estimate_tilt(img, cen, R, e.mrad_per_px, method="symmetry")
        out["twofold"] = (float(ty), float(tx))
        return out

    def _init_thickness_from_ibf(self, decision):
        """bo.params.thickness_A and simulation.thickness.max_A from I_BF / vacuum (inside the configured range)."""
        from bott.initial_guess import IBFCurves, ibf_ratio, thickness_bounds
        e, o = self.exp, self.cfg["bo"]["thickness_init_ibf"]
        if e.vacuum is None:
            raise ValueError("bo.thickness_init = ibf needs the vacuum reference")
        cur = IBFCurves.load(o["path"], float(o["radius_mrad"]))
        vc = e.vacuum_center_px if e.vacuum_center_px is not None else e.center_px
        I = ibf_ratio(e.pattern, e.center_px, e.mrad_per_px, e.vacuum, vc, e.dose_scale, cur.radius_mrad)
        if decision["mode"] == "seed":
            mags = [float(np.hypot(*decision["tilt"]))]
        else:
            mags = [float(np.hypot(*c["tilt"])) for c in decision["candidates"]]
        lo, hi, info = thickness_bounds(I, mags, cur, float(o["offset"]), float(o["lo_factor"]), float(o["hi_factor"]))
        p = self.cfg["bo"]["params"]["thickness_A"]
        if np.isfinite(lo) and np.isfinite(hi):
            lo, hi = max(float(p[0]), lo), min(float(p[1]), hi)
            if hi - lo < 1.0:                                  # estimate outside the configured range: keep it
                lo, hi = float(p[0]), float(p[1])
        else:
            lo, hi = float(p[0]), float(p[1])
        self.cfg["bo"]["params"]["thickness_A"] = [lo, hi]
        sim_t = self.cfg["simulation"]["thickness"]
        sim_t["max_A"] = min(float(sim_t["max_A"]), hi)
        self.thickness_init = {**info, "lo_A": lo, "hi_A": hi, "configured_A": [float(p[0]), float(p[1])]}
        log.info(f"thickness init (I_BF {I:.4f}, |tilt| {mags}): estimates {info['estimates_A']} -> [{lo:.0f}, {hi:.0f}] A")

    def _narrow_tilt(self, ty, tx, halfwidth):
        """Tilt bounds -> (ty, tx) +- halfwidth inside the configured range; the point becomes the first BO sample."""
        est = {"tilt_y_mrad": ty, "tilt_x_mrad": tx}
        for k, v in est.items():
            if k not in self.names:
                continue
            i = self.names.index(k)
            lo, hi = self.bounds[i]
            w = min(halfwidth, (hi - lo) / 2)
            c = min(max(v, lo + w), hi - w)                   # the window stays inside the configured range
            self.bounds[i] = (c - w, c + w)
        self._seed_point(ty, tx)

    def _seed_point(self, ty, tx):
        est = {"tilt_y_mrad": ty, "tilt_x_mrad": tx}
        x0 = [min(max(est.get(k, self.theta0 if k == "inplane_rotation_deg" else 0.0), lo), hi)
              for k, (lo, hi) in zip(self.names, self.bounds)]
        self.manual_init = [x0] + self.manual_init

    def _fallback_bounds(self):
        fb = self.cfg["bo"]["tilt_init_fallback_mrad"]
        if fb is not None:
            for k in ("tilt_y_mrad", "tilt_x_mrad"):
                if k in self.names:
                    i = self.names.index(k)
                    self.bounds[i] = (max(self.bounds[i][0], -float(fb)), min(self.bounds[i][1], float(fb)))

    def _init_tilt_bfdf(self, decision, halfwidth):
        """Round-8 rule: BF & DF agree -> seed; else screen the candidates by the loss; untrusted -> fallback bounds."""
        from bott.initial_guess import screen
        b = self.cfg["bo"]
        self.tilt_init = {"method": "bfdf", "mode": decision["mode"], "estimates": decision["estimates"],
                          "agreement_mrad": decision["agreement_mrad"], "halfwidth_mrad": halfwidth, "used": False}
        if decision["mode"] == "seed":
            ty, tx = decision["tilt"]
        else:
            sc = b["tilt_init_screen"]
            lo, hi = self.t_range

            def loss_fn(ty, tx):
                t, loss = self.loss_stack(ty, tx, t_stop=hi)
                sel = (t >= lo - 1e-9) & (t <= hi + 1e-9)
                return float(np.min(loss[sel]))

            res = screen(decision["candidates"], loss_fn, float(sc["half_mrad"]), int(sc["n"]))
            self.tilt_init["screen"] = res
            ty, tx = res["best"]["tilt"]
            if sc["max_loss"] is not None and res["best"]["loss"] > float(sc["max_loss"]):
                self.tilt_init["mode"] = "wide"
                self._fallback_bounds()
                self._seed_point(ty, tx)
                self.tilt_init.update(tilt_y_mrad=ty, tilt_x_mrad=tx, bounds=[list(v) for v in self.bounds])
                log.info(f"tilt init (bfdf): screened loss {res['best']['loss']:.3f} > {sc['max_loss']}: wide bounds "
                         f"{self.bounds}, first point ({ty:+.2f}, {tx:+.2f})")
                return
        self._narrow_tilt(ty, tx, halfwidth)
        self.tilt_init.update(tilt_y_mrad=ty, tilt_x_mrad=tx, used=True, bounds=[list(v) for v in self.bounds])
        log.info(f"tilt init (bfdf, {self.tilt_init['mode']}): ({ty:+.2f}, {tx:+.2f}) mrad -> bounds {self.bounds}")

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
            self._fallback_bounds()
            self.tilt_init["bounds"] = [list(b) for b in self.bounds]
            log.info(f"tilt init: no zone-axis centre (z = {info['z']:.1f}, edge {info['edge_steps']}, "
                     f"prominence {info['prominence']:.2f}); tilt bounds {self.bounds}")
            return
        self.tilt_init["used"] = True
        self._narrow_tilt(ty, tx, halfwidth)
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

    def loss_stack(self, tilt_y, tilt_x, theta=None, t_stop=None, exact=False):
        """Pixel loss at every exit plane for one tilt: (thickness (n,), loss (n,)). exact: full canvas."""
        th = self.theta0 if theta is None else theta
        P, t = self.fm.stack(tilt_y, tilt_x, th, t_stop=t_stop, exact=exact)
        obj = self.objective
        if exact:
            if self._objective_exact is None:
                b = self.cfg["bo"]
                self._objective_exact = Objective(self.fm.target(self.exp, exact=True), b["reduction"], b["loss"],
                                                  b["tile_scale"])
            obj = self._objective_exact
        return t, obj.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()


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
            "blur_sigma_px": pr.fm.det.sigma, "blur_sigma_detector_px": pr.fm.sigma_detector,
            "blur_sigma_window_px": pr.fm.sigma_window, "tilt_init": pr.tilt_init, "thickness_init": pr.thickness_init,
            "window_px": pr.fm.sim.window_px() if pr.fm.sim.engine == "cupy" else None,
            "config": cfg, "config_effective": pr.cfg}
    res = run_bo(pr.evaluate, pr.names, pr.bounds, pr.objective, algo=b["algo"], trial=trial, n_init=b["n_init"],
                 max_iter=b["max_iter"], eicf=b["eicf"], fixed_noise=b["gp"]["fixed_noise"],
                 manual_init=pr.manual_init, checkpoint=out / f"trial_{trial}.pt", device=b["device"],
                 extra_meta=meta)
    best = res.best()
    best = {**pr.full_params([best[k] for k in pr.names]), **{k: v for k, v in best.items() if k != "profile"}}
    # polish: one simulation to the top of the thickness range at the best tilt gives the loss at every exit plane;
    # with a simulator window, on the full canvas (the window's thickness optimum is biased on thick crystals)
    exact = bool(b["polish_exact"]) and pr.fm.sim.engine == "cupy" and pr.fm.sim.window_px() is not None
    tb = (best["tilt_y_mrad"], best["tilt_x_mrad"], best["inplane_rotation_deg"])
    if exact:
        tw, lw = pr.loss_stack(*tb, t_stop=pr.t_range[1])
        sw = (tw >= pr.t_range[0] - 1e-9) & (tw <= pr.t_range[1] + 1e-9)
        j = int(np.argmin(np.where(sw, lw, np.inf)))
        best.update(thickness_window_A=float(tw[j]), loss_window=float(lw[j]))
    t, loss = pr.loss_stack(*tb, t_stop=pr.t_range[1], exact=exact)
    sel = (t >= pr.t_range[0] - 1e-9) & (t <= pr.t_range[1] + 1e-9)
    i = int(np.argmin(np.where(sel, loss, np.inf)))
    best.update(thickness_polished_A=float(t[i]), loss_polished=float(loss[i]), polish_exact=exact)
    np.savez(out / f"trial_{trial}_thickness_curve.npz", thickness_A=t[sel], loss=loss[sel])
    log.info(f"best: {best}")
    if cfg["output"]["save_patterns"]:
        x = [best[k] for k in pr.names]
        img, _ = pr.evaluate(x)
        np.savez(out / f"trial_{trial}_best.npz", sim=img, target=pr.target, **{k: v for k, v in best.items()
                                                                                if np.isscalar(v)})
    return res, best, out
