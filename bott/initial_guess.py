"""Initial guesses for the BO from the experimental pattern alone (round 8, docs/reports/2026-12-09-bott-round8-report).

The estimators here are rough solvers: each reads one feature of the pattern and returns a value in milliseconds or
seconds, and its only job is to seed the BO and set its bounds. The BO is the solver.

Thickness
    I_BF(r) / I_incident, the intensity within r of the optic axis over the vacuum counts, falls with thickness
    through thermal diffuse scattering (static patterns hardly move). It is inverted on frozen-phonon curves
    (data/si/ibf_curves_*.npz, scripts/synthetic/make_ibf_table.py) at the tilt magnitude, with one offset per session
    (delta = I_sim - I_exp, calibrated on datasets of known thickness; 0.019 on 2026-09-09).
Simulator window
    The window must hold the probe as it spreads through the crystal: width >= 2.5 alpha t_max (0.75 px per A of
    t_max at dx 0.10 A, 30 mrad: the round-8 bench), in steps of 64 px, at least 128 px.
Tilt
    bf_dip (TDS absorption dip in the BF disk) and df_twofold (2-fold centre of the dark-field Kikuchi bands) read
    different physics. When they agree within agree_mrad, their mean seeds the BO (simulation 24/24, session 19/19).
    Otherwise every distinct candidate is refined on a small grid by the BOTT loss and the best one seeds the BO;
    a screened loss above a threshold means none is trusted and the wide search runs.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from math import ceil

import numpy as np

log = logging.getLogger(__name__)


# -- thickness --------------------------------------------------------------------------------------------------------

def _within(img, center_px, mrad_per_px, r_mrad):
    p = np.asarray(img, float)
    rr, cc = np.indices(p.shape)
    return float(p[np.hypot(rr - center_px[0], cc - center_px[1]) * mrad_per_px <= r_mrad].sum())


def ibf_ratio(pattern, center_px, mrad_per_px, vacuum, vacuum_center_px, dose_scale=1.0, r_mrad=28.0):
    """I_BF(r) of the pattern over I_BF(r) of the vacuum (about its own centre) times the dose scale.

    The same quantity as the simulated curves, I_BF(r, t) / I_BF(r, incident probe): the vacuum's fraction within r
    (0.87 at 28 mrad on the 2026-09-09 session, through the disk edge and the detector blur) cancels."""
    return _within(pattern, center_px, mrad_per_px, r_mrad) / (
        dose_scale * _within(vacuum, vacuum_center_px, mrad_per_px, r_mrad))


@dataclass
class IBFCurves:
    tilt_mag_mrad: np.ndarray          # (m,)
    thickness_A: np.ndarray            # (n,)
    ibf: np.ndarray                    # (m, n) at the chosen radius
    radius_mrad: float

    @classmethod
    def load(cls, path, r_mrad=28.0, kind="phonon"):
        d = np.load(path)
        k = int(np.argmin(abs(d["radii_mrad"] - r_mrad)))
        if abs(float(d["radii_mrad"][k]) - r_mrad) > 0.5:
            raise ValueError(f"{path}: no curve at r = {r_mrad} mrad (have {d['radii_mrad'].tolist()})")
        return cls(d["tilt_mag_mrad"].astype(float), d["thickness_A"].astype(float),
                   d[f"ibf_{kind}"][..., k].astype(float), float(d["radii_mrad"][k]))

    def curve(self, tilt_mag):
        """I_BF(t) at |tilt|, linear in |tilt| between the tabulated magnitudes (clamped at the ends)."""
        m = self.tilt_mag_mrad
        x = float(np.clip(tilt_mag, m[0], m[-1]))
        j = int(np.clip(np.searchsorted(m, x) - 1, 0, len(m) - 2))
        w = (x - m[j]) / (m[j + 1] - m[j])
        return (1 - w) * self.ibf[j] + w * self.ibf[j + 1]

    def at(self, thickness, tilt_mag):
        return float(np.interp(thickness, self.thickness_A, self.curve(tilt_mag)))


def thickness_from_ibf(I, tilt_mag, curves: IBFCurves, offset=0.0):
    """Thickness at which the curve at |tilt| minus the session offset first reaches I; NaN if it never does."""
    c = curves.curve(tilt_mag) - offset
    t = curves.thickness_A
    s = np.flatnonzero((c[:-1] - I) * (c[1:] - I) <= 0)
    if len(s) == 0:
        return float("nan")
    i = s[0]
    a, b = c[i], c[i + 1]
    return float(t[i] if a == b else t[i] + (I - a) / (b - a) * (t[i + 1] - t[i]))


def thickness_bounds(I, tilt_mags, curves: IBFCurves, offset=0.0, lo_factor=0.6, hi_factor=1.6):
    """Thickness range for the BO from I_BF when the tilt is only known as a set of candidate magnitudes.

    The curve falls faster at larger tilt, so the smallest |tilt| gives the largest estimate: the range runs from
    lo_factor x the smallest estimate to hi_factor x the largest. Returns (lo, hi, info); (nan, nan) if no candidate
    inverts."""
    est = [thickness_from_ibf(I, m, curves, offset) for m in tilt_mags]
    ok = [e for e in est if np.isfinite(e)]
    info = {"ibf": float(I), "offset": float(offset), "tilt_mags_mrad": [float(m) for m in tilt_mags],
            "estimates_A": est, "radius_mrad": curves.radius_mrad}
    if not ok:
        return float("nan"), float("nan"), info
    return lo_factor * min(ok), hi_factor * max(ok), info


# -- simulator window ---------------------------------------------------------------------------------------------

def window_px(t_max_A, dx_A, semiangle_mrad, factor=2.5, step=64, min_px=192):
    """Window width (px) holding the probe spread through t_max: factor * alpha * t_max / dx, in steps of `step`.

    At least min_px: a 128 px window (12.8 A at 0.10 A) also cuts the vacuum probe's tails (round 9, 1758 at 219 A:
    loss 0.37 against the full canvas, 0.11 at 192 px, 0.05 at 256 px; scripts/synthetic/bench_detect_pad.py)."""
    w = factor * semiangle_mrad * 1e-3 * t_max_A / dx_A
    return int(max(min_px, step * ceil(w / step - 1e-9)))


# -- tilt -------------------------------------------------------------------------------------------------------------

def tilt_decision(estimates, agree_mrad=3.0, dedupe_mrad=2.0, seed_pair=("bf_dip", "df_twofold")):
    """Seed when the BF and DF estimates agree; else the distinct candidates to screen.

    estimates: {name: (tilt_y, tilt_x)} in mrad (detector frame), in screening order."""
    a, b = (np.asarray(estimates[k], float) if k in estimates else None for k in seed_pair)
    if a is not None and b is not None and np.hypot(*(a - b)) <= agree_mrad:
        m = (a + b) / 2
        return {"mode": "seed", "tilt": (float(m[0]), float(m[1])), "agreement_mrad": float(np.hypot(*(a - b)))}
    cands = []
    for name, t in estimates.items():
        t = np.asarray(t, float)
        if not np.all(np.isfinite(t)):
            continue
        if any(np.hypot(*(t - np.asarray(c["tilt"]))) < dedupe_mrad for c in cands):
            continue
        cands.append({"name": name, "tilt": (float(t[0]), float(t[1]))})
    return {"mode": "screen", "candidates": cands,
            "agreement_mrad": None if a is None or b is None else float(np.hypot(*(a - b)))}


def screen(candidates, loss_fn, half_mrad=3.0, n=5):
    """Refine every candidate on an n x n grid of +-half_mrad by loss_fn(tilt_y, tilt_x) -> float; pick the lowest."""
    off = np.linspace(-half_mrad, half_mrad, n)
    out, n_eval = [], 0
    log.info(f"tilt screen: {len(candidates)} candidates x {n * n} points (+-{half_mrad} mrad)")
    for i, c in enumerate(candidates):
        best = (np.inf, None)
        t0 = time.perf_counter()
        for dy in off:
            for dx in off:
                ty, tx = c["tilt"][0] + dy, c["tilt"][1] + dx
                v = float(loss_fn(ty, tx))
                n_eval += 1
                if v < best[0]:
                    best = (v, (float(ty), float(tx)))
        out.append({**c, "loss": best[0], "tilt_refined": best[1]})
        log.info(f"tilt screen {i + 1}/{len(candidates)} {c['name']} ({c['tilt'][0]:+.2f}, {c['tilt'][1]:+.2f}): best "
                 f"{best[0]:.4f} at ({best[1][0]:+.2f}, {best[1][1]:+.2f}) mrad, {time.perf_counter() - t0:.0f} s")
    k = int(np.argmin([c["loss"] for c in out]))
    return {"candidates": out, "best": {"name": out[k]["name"], "tilt": out[k]["tilt_refined"], "loss": out[k]["loss"],
                                        "start": out[k]["tilt"]}, "n_evaluations": n_eval}
