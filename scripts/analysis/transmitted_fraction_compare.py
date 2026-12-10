"""Thickness from the transmitted fraction F(R) = counts within R / incident, against frozen-phonon simulation.

Two observables. F(R), the fraction within R, carries the dose scale and detector-linearity errors in full and
turned out radius-dependent (a constant offset does not hold). The annulus A = F(60) - F(40), the fraction scattered
into 40-60 mrad, is nearly free of them (A ~ 1-3 % of the incident beam, so a dose error scales it negligibly) and
is calibrated on the thin datasets as A_exp = e + k A_sim (e: diffuse intensity the model lacks, the same on every
thin dataset). The annulus result is the one to use.

Calibration on the thin datasets (thickness from the phonon profile, well determined): the residual
F_exp - F_sim(t_phonon) per radius gives the experimental offset (dose scale, detector linearity) and its scatter.
Thick datasets: F_sim at each branch's tilt and thickness against F_exp - offset, and the thickness that F_exp
implies on each branch's tilt curve.

    python scripts/analysis/transmitted_fraction_compare.py --dir ~/scratch/bott-bench/r9/ftrans \
        --svp ~/scratch/bott-bench/r9/thick/static_vs_phonon.json --branch ~/scratch/bott-bench/r9/thick/branch_fits.json \
        --json compare.json --fig ftrans.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

THICK = ["1857", "1858", "1859", "1901", "1903", "1905", "1907", "1908", "1910"]


def f_at(sim, j, R, t):
    """Simulated F at radius R (must be one of the radii) and thickness t for tilt index j (linear in t)."""
    k = int(np.flatnonzero(np.isclose(sim["radii_mrad"], R))[0])
    return float(np.interp(t, sim["thickness_A"], sim["F"][j, :, k]))


def t_from_f(sim, j, R, F):
    """Thickness at which the (monotonically falling) simulated F(R, t) equals F; nan outside the curve."""
    k = int(np.flatnonzero(np.isclose(sim["radii_mrad"], R))[0])
    t, f = sim["thickness_A"], sim["F"][j, :, k]
    i = np.flatnonzero((f[:-1] >= F) & (f[1:] < F))
    if not len(i):
        return float("nan")
    i = i[0]
    return float(t[i] + (f[i] - F) / (f[i] - f[i + 1]) * (t[i + 1] - t[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--svp", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--radii", type=float, nargs="+", default=[40.0, 50.0, 60.0])
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    exp = json.load(open(d / "exp_fractions.json"))
    svp = {r["name"]: r for r in json.load(open(a.svp))}
    br = json.load(open(a.branch))
    sims = {p.stem: dict(np.load(p)) for p in sorted((d / "sim").glob("*.npz"))}
    out = {"calibration": {}, "thin": {}, "thick": {}}
    thin = [n for n in sorted(sims) if n not in THICK]
    for R in a.radii:
        key = f"{R:g}"
        res = {n: exp[n]["F"][key] - f_at(sims[n], 0, R, svp[n]["t_phonon"]) for n in thin}
        v = np.array(list(res.values()))
        out["calibration"][key] = {"offset": float(v.mean()), "sd": float(v.std(ddof=1)), "n": len(v),
                                   "residuals": res}
        print(f"R {key}: thin-dataset offset F_exp - F_sim = {v.mean():+.4f} +- {v.std(ddof=1):.4f} (n {len(v)})")
    for R in a.radii:
        key, cal = f"{R:g}", out["calibration"][f"{R:g}"]
        for n in thin:                                                # leave-one-out thickness on the thin datasets
            others = [x for m, x in cal["residuals"].items() if m != n]
            t = t_from_f(sims[n], 0, R, exp[n]["F"][key] - float(np.mean(others)))
            out["thin"].setdefault(n, {})[key] = {"t_from_F": t, "t_phonon": svp[n]["t_phonon"]}
        err = [out["thin"][n][key]["t_from_F"] - svp[n]["t_phonon"] for n in thin]
        err = np.array([e for e in err if np.isfinite(e)])
        cal["loo_rms_A"] = float(np.sqrt(np.mean(err ** 2)))
        cal["loo_bias_A"] = float(err.mean())
        print(f"R {key}: leave-one-out thickness on thin datasets: rms {cal['loo_rms_A']:.0f} A, bias {cal['loo_bias_A']:+.0f} A")
    for n in THICK:
        if n not in sims:
            continue
        s, b = sims[n], br[n]
        thin_t = b["thin"]["thickness_A"] if "thin" in b else None
        row = {}
        for R in a.radii:
            key, cal = f"{R:g}", out["calibration"][f"{R:g}"]
            Fc = exp[n]["F"][key] - cal["offset"]
            dF = cal["sd"]
            r = {"F_exp_corrected": Fc, "F_sd": dF,
                 "t_from_F_thin_tilt": t_from_f(s, 0, R, Fc), "t_from_F_thick_tilt": t_from_f(s, 1, R, Fc),
                 "t_range_thick_tilt": [t_from_f(s, 1, R, Fc + dF), t_from_f(s, 1, R, Fc - dF)],
                 "F_thick_branch": f_at(s, 1, R, b["thick"]["thickness_A"])}
            if thin_t is not None:
                r["F_thin_branch"] = f_at(s, 0, R, thin_t)
            row[key] = r
        out["thick"][n] = row
        r = row[f"{a.radii[-1]:g}"]
        print(f"{n}: F_exp(corr) {r['F_exp_corrected']:.4f} +- {r['F_sd']:.4f} | thin branch "
              f"{r.get('F_thin_branch', float('nan')):.4f} ({thin_t if thin_t else float('nan'):.0f} A) | thick branch "
              f"{r['F_thick_branch']:.4f} ({b['thick']['thickness_A']:.0f} A) | t from F (thick tilt) "
              f"{r['t_from_F_thick_tilt']:.0f} A [{r['t_range_thick_tilt'][0]:.0f}, {r['t_range_thick_tilt'][1]:.0f}]")
    out["annulus"] = annulus(exp, sims, svp, br, thin)
    Path(a.json).write_text(json.dumps(out, indent=1))


def ann_curve(sim, j, r_in=40.0, r_out=60.0):
    r = list(sim["radii_mrad"])
    return sim["thickness_A"], sim["F"][j, :, r.index(r_out)] - sim["F"][j, :, r.index(r_in)]


def ann_t(sim, j, A):
    """First thickness where the simulated annulus fraction reaches A (it rises ~linearly, with 1e-5 ripples)."""
    t, a = ann_curve(sim, j)
    i = np.flatnonzero((a[:-1] < A) & (a[1:] >= A))
    if not len(i):
        return float("nan")
    i = i[0]
    return float(t[i] + (A - a[i]) / (a[i + 1] - a[i]) * (t[i + 1] - t[i]))


def annulus(exp, sims, svp, br, thin):
    A_exp = {n: exp[n]["F"]["60"] - exp[n]["F"]["40"] for n in exp}
    x = np.array([np.interp(svp[n]["t_phonon"], *ann_curve(sims[n], 0)) for n in thin])
    y = np.array([A_exp[n] for n in thin])
    M = np.vstack([np.ones_like(x), x]).T
    (e, k), *_ = np.linalg.lstsq(M, y, rcond=None)
    r = y - M @ np.array([e, k])
    s = float(np.sqrt((r ** 2).sum() / (len(x) - 2)))
    cov = s ** 2 * np.linalg.inv(M.T @ M)
    add = y - x
    out = {"fit": {"e": float(e), "k": float(k), "se_e": float(np.sqrt(cov[0, 0])), "se_k": float(np.sqrt(cov[1, 1])),
                   "resid_sd": s, "A_sim_range": [float(x.min()), float(x.max())]},
           "additive": {"e": float(add.mean()), "sd": float(add.std(ddof=1))},
           "thin": {n: {"A_exp": A_exp[n], "A_sim": float(xi), "t_phonon": svp[n]["t_phonon"]} for n, xi in zip(thin, x)},
           "thick": {}}
    loo = []
    for i, n in enumerate(thin):                                  # leave-one-out, fitted model
        msk = np.arange(len(thin)) != i
        (ei, ki), *_ = np.linalg.lstsq(M[msk], y[msk], rcond=None)
        loo.append(ann_t(sims[n], 0, (y[i] - ei) / ki) - svp[n]["t_phonon"])
    loo = np.array(loo)
    out["fit"]["loo_rms_A"], out["fit"]["loo_bias_A"] = float(np.sqrt(np.nanmean(loo ** 2))), float(np.nanmean(loo))
    print(f"annulus 40-60: A_exp = {e:.4f} + {k:.3f} A_sim (se {out['fit']['se_e']:.4f}, {out['fit']['se_k']:.3f}; "
          f"resid sd {s:.4f}); additive excess {add.mean():.4f} +- {add.std(ddof=1):.4f}; thin leave-one-out "
          f"rms {out['fit']['loo_rms_A']:.0f} A, bias {out['fit']['loo_bias_A']:+.0f} A")
    for n in THICK:
        if n not in sims:
            continue
        b, sm = br[n], sims[n]
        tk = b["thick"]["thickness_A"]
        tn = b["thin"]["thickness_A"] if "thin" in b else None
        row = {"A_exp": A_exp[n],
               "t_fit": ann_t(sm, 1, (A_exp[n] - e) / k),
               "t_fit_range": [ann_t(sm, 1, (A_exp[n] - e - s) / k), ann_t(sm, 1, (A_exp[n] - e + s) / k)],
               "t_additive": ann_t(sm, 1, A_exp[n] - add.mean()),
               "A_pred_thick": float(e + k * np.interp(tk, *ann_curve(sm, 1))),
               "A_pred_thin": None if tn is None else float(e + k * np.interp(tn, *ann_curve(sm, 0))),
               "k_needed_thick": float((A_exp[n] - e) / np.interp(tk, *ann_curve(sm, 1)))}
        out["thick"][n] = row
        print(f"{n}: A_exp {row['A_exp']:.4f} | predicted thin {row['A_pred_thin'] or float('nan'):.4f} ({tn or float('nan'):.0f} A) "
              f"thick {row['A_pred_thick']:.4f} ({tk:.0f} A) | t from A {row['t_fit']:.0f} A "
              f"[{row['t_fit_range'][0]:.0f}, {row['t_fit_range'][1]:.0f}] (additive {row['t_additive']:.0f}) | "
              f"k needed for thick {row['k_needed_thick']:.2f}")
    return out


if __name__ == "__main__":
    main()
