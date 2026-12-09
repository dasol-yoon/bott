"""Tilt-initialisation estimators on simulated PACBEDs of known tilt (Si [110], bf_thickness_curves.py output).

The simulated patterns (the configuration average with phonons, detector frame, 1.0224 mrad/px) are optionally blurred
with a Gaussian detector PSF and given Poisson noise at a total dose, then passed through the same estimator calls
as the session (session_init_estimators.estimates):

    twofold    laue.estimate_tilt(method='symmetry'), round-7 auto init (with its gate)
    twofold_z  the same with the significance norm, min_overlap 0.1, search 50 mrad
    bf_dip     zone_axis.bf_dip on pattern / vacuum (vacuum = the plane-0 pattern: the incident probe)
    df_twofold zone_axis.df_twofold (BF disk masked)

The truth is the simulated detector-frame tilt. Output: JSON rows (tilt, thickness, method, estimate, error, z, gate)
and a figure of error against thickness per tilt.

    python scripts/analysis/validate_tilt_estimators.py --npz bf_curves_ph_0-9.npz --out tilt_validation.png \
        --json tilt_validation.json --psf 1.0 --dose 1e8
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))

METHODS = ("twofold", "twofold_z", "bf_dip", "df_twofold")


def degrade(p, psf_px, dose, rng):
    from scipy.ndimage import gaussian_filter
    q = gaussian_filter(p, psf_px) if psf_px > 0 else p.copy()
    if dose:
        q = rng.poisson(q / q.sum() * dose).astype(np.float64)
    return q


def run_estimators(pat, vac, center, R, mpp):
    from bott import laue, zone_axis
    out = {}
    ty, tx, info = laue.estimate_tilt(pat, center, R, mpp, method="symmetry")
    out["twofold"] = {"tilt": [ty, tx], "gate": bool(info["significant"]), "z": float(info["z"])}
    ty, tx, info = laue.estimate_tilt(pat, center, R, mpp, method="symmetry", norm="z", min_overlap=0.1,
                                      search_mrad=50.0)
    out["twofold_z"] = {"tilt": [ty, tx], "z": float(info["z"])}
    pos, info = zone_axis.bf_dip(pat, vac, center, R)
    t = laue.SIGN * pos * mpp
    out["bf_dip"] = {"tilt": [float(t[0]), float(t[1])], "z": float(info["z"]), "depth": float(info["depth"]),
                     "edge_px": float(info["edge_px"])}
    pos, info = zone_axis.df_twofold(pat, center, R)
    t = laue.SIGN * np.asarray(pos) * mpp
    out["df_twofold"] = {"tilt": [float(t[0]), float(t[1])], "z": float(info.get("z", np.nan))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True, help="one or more files; patterns are averaged by n_configs")
    ap.add_argument("--thickness", type=float, nargs="+", default=[100, 200, 300, 400, 600, 800, 1000, 1200])
    ap.add_argument("--conv-mrad", type=float, default=30.0)
    ap.add_argument("--psf", type=float, default=1.0, help="detector PSF sigma [px]")
    ap.add_argument("--dose", type=float, default=1e8, help="total counts per PACBED (0: no noise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    ds = [np.load(f) for f in a.npz]
    d = ds[0]
    meta = json.loads(str(d["meta"]))
    w = np.array([float(x["n_configs"]) for x in ds])
    pats = sum(wi * x["patterns"].astype(np.float64) for wi, x in zip(w, ds)) / w.sum()
    pt, tilts = d["pattern_thickness_A"], d["tilts_det"]
    mpp, center = float(meta.get("det_mrad_per_px", 1.0224)), np.array(meta.get("det_center", (64.0, 64.0)))
    R = a.conv_mrad / mpp
    rng = np.random.default_rng(a.seed)
    rows = []
    for i, tr in enumerate(tilts):
        vac = degrade(pats[i, 0], a.psf, 0, rng)
        for tA in a.thickness:
            k = int(np.argmin(abs(pt - tA)))
            pat = degrade(pats[i, k], a.psf, a.dose, rng)
            vac_s = vac * pat.sum() / pats[i, k].sum()          # same dose scale as the pattern
            est = run_estimators(pat, vac_s, center, R, mpp)
            for m, v in est.items():
                err = float(np.hypot(*(np.asarray(v["tilt"]) - tr)))
                rows.append({"tilt_index": i, "dir": meta["tilts"][i][0], "tilt_mag": float(np.hypot(*tr)),
                             "truth": [float(tr[0]), float(tr[1])], "thickness_A": float(pt[k]), "method": m,
                             "err_mrad": err, **v})
            print(f"{meta['tilts'][i][0]} |tilt| {np.hypot(*tr):4.0f}  t {pt[k]:5.0f}  "
                  + "  ".join(f"{m} {np.hypot(*(np.asarray(v['tilt']) - tr)):5.1f}"
                              + (" G" if v.get("gate") else "") for m, v in est.items()), flush=True)
    json.dump({"psf_px": a.psf, "dose": a.dose, "npz": a.npz, "n_configs": float(w.sum()), "rows": rows}, open(a.json, "w"), indent=1)

    from _style import plt, setup
    setup()
    fig, ax = plt.subplots(1, len(METHODS), figsize=(4.2 * len(METHODS), 4.2), sharey=True)
    cmap = plt.get_cmap("viridis")
    for x, m in zip(ax, METHODS):
        for i, tr in enumerate(tilts):
            r = [q for q in rows if q["tilt_index"] == i and q["method"] == m]
            mag = np.hypot(*tr)
            x.plot([q["thickness_A"] for q in r], [q["err_mrad"] for q in r], "o-" if meta["tilts"][i][0] == "A" else "s:",
                   color=cmap(min(mag, 40) / 42), ms=4, lw=1.2, label=f"{meta['tilts'][i][0]} {mag:.0f}")
            if m == "twofold":
                g = [q for q in r if q["gate"]]
                x.plot([q["thickness_A"] for q in g], [q["err_mrad"] for q in g], "o", mfc="none", mec="red", ms=8)
        x.axhline(3, color="#888", lw=0.8, ls="--")
        x.set_yscale("symlog", linthresh=3)
        x.set_title(m + (" (red ring: gate passed)" if m == "twofold" else ""), fontsize=9, loc="left")
        x.set_xlabel("thickness [Å]")
    ax[0].set_ylabel("error against true tilt [mrad]")
    ax[-1].legend(fontsize=7, title="dir |tilt|", title_fontsize=7, ncol=2)
    fig.suptitle(f"Tilt estimators on simulated Si [110] PACBEDs (phonon average, PSF {a.psf} px, dose {a.dose:.0e})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)


if __name__ == "__main__":
    main()
