"""Integrated BF intensity against thickness: simulated curves (static, frozen phonons) and the session datasets.

Quantity, identical in simulation and experiment: I_rel(t) = I_BF(r, t) / I_BF(r, vacuum), r = 28 mrad (inside the
disk edge, so the detector blur of the experiment does not matter), relative to the same integral of the vacuum.

Panels
  (a) I_rel(t) at tilts 0-25 mrad (direction A), frozen phonons (solid, mean of the configurations, band = their
      spread) and static (dashed)
  (b) larger tilts (30, 40 mrad) and the second direction B at 10 and 20 mrad: is the curve a function of |tilt| only?
  (c) the 29 session datasets at their round-7 BOTT thickness, coloured by |tilt|, over the phonon curves
  (d) thickness guess: invert the phonon curve at the dataset's |tilt| (interpolated between simulated tilts),
      against the BOTT thickness; and the thickness error per mrad of tilt error, dt/dtilt = -(dI/dtilt)/(dI/dt)

    python scripts/analysis/plot_bf_thickness.py --static bf_curves_static.npz --phonons bf_curves_ph_*.npz \
        --exp bf_intensity.json --out bf_thickness.png --json bf_thickness.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def load_curves(files, r_mrad):
    ibf, meta, t = [], None, None
    for f in files:
        d = np.load(f)
        k = int(np.argmin(abs(d["radii_mrad"] - r_mrad)))
        ibf.append(d["ibf"][..., k])                                # (configs, tilts, planes)
        meta, t = json.loads(str(d["meta"])), d["thickness_A"]
    ibf = np.concatenate(ibf, 0)
    rel = ibf / ibf[:, :, :1]                                       # plane 0 = the incident probe (vacuum)
    return rel, t, meta


def invert(curve_t, curve_I, I, t_max=None):
    """Thickness at which a (mostly decreasing) curve first reaches I; NaN if never."""
    m = np.isfinite(curve_I)
    for i in range(1, len(curve_t)):
        a, b = curve_I[i - 1], curve_I[i]
        if (a - I) * (b - I) <= 0 and a != b:
            return float(curve_t[i - 1] + (I - a) / (b - a) * (curve_t[i] - curve_t[i - 1]))
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", required=True)
    ap.add_argument("--phonons", nargs="+", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--radius", type=float, default=28.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    setup()
    st, t, meta = load_curves([a.static], a.radius)
    ph, t2, _ = load_curves(a.phonons, a.radius)
    assert np.allclose(t, t2)
    tilts = meta["tilts"]                                           # [dir, |tilt|, ty, tx]
    A = [i for i, x in enumerate(tilts) if x[0] == "A"]
    B = [i for i, x in enumerate(tilts) if x[0] == "B"]
    mags = np.array([tilts[i][1] for i in A])
    phm, phs = ph.mean(0), ph.std(0)
    exp = json.load(open(a.exp))
    ke = exp[0]["radii_mrad"].index(a.radius)
    for e in exp:
        e["I_rel"] = e["ibf"][ke] / e["ibf_vacuum"][ke]

    cmap = plt.get_cmap("viridis")
    col = lambda m: cmap(min(m, 40) / 42)
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))
    a0, a1, a2, a3 = ax.flat
    for i in A:
        m = tilts[i][1]
        if m > 25:
            continue
        a0.plot(t, phm[i], color=col(m), lw=2, label=f"{m:.0f} mrad")
        a0.fill_between(t, phm[i] - phs[i], phm[i] + phs[i], color=col(m), alpha=0.2, lw=0)
        a0.plot(t, st[0, i], color=col(m), lw=1.2, ls="--")
    a0.set_title(f"(a) Direction A, 0-25 mrad. Solid: phonons ({ph.shape[0]} configs, ±1 sd); dashed: static",
                 fontsize=9, loc="left")
    a0.legend(fontsize=8, title="|tilt|", title_fontsize=8, ncol=2)
    for i in A:
        m = tilts[i][1]
        if m in (10, 20, 30, 40):
            a1.plot(t, phm[i], color=col(m), lw=2, label=f"A {m:.0f} mrad")
    for i in B:
        m = tilts[i][1]
        a1.plot(t, phm[i], color=col(m), lw=2, ls=":", label=f"B {m:.0f} mrad")
    a1.set_title("(b) Direction A (solid) vs B (dotted), and 30-40 mrad; phonons", fontsize=9, loc="left")
    a1.legend(fontsize=8)
    for i in A:
        a2.plot(t, phm[i], color=col(tilts[i][1]), lw=1.2, alpha=0.8)
    for e in exp:
        a2.plot(e["thickness_A"], e["I_rel"], "o", ms=7, color=col(e["tilt_mag_mrad"]), mec="black", mew=0.6)
        a2.annotate(e["name"][1:], (e["thickness_A"], e["I_rel"]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    a2.set_title("(c) Datasets at the round-7 BOTT thickness (colour = |tilt|)",
                 fontsize=9, loc="left")
    # (d) inversion with |tilt| known, curves interpolated in |tilt| (direction A); raw, and with the session offset
    # delta = I_phonon(t_BOTT) - I_exp calibrated leave-one-out (one scalar for the whole session)
    def curve_at(m):
        j = int(np.clip(np.searchsorted(mags, m) - 1, 0, len(mags) - 2))
        w = (m - mags[j]) / (mags[j + 1] - mags[j])
        return (1 - w) * phm[A[j]] + w * phm[A[j + 1]], j
    rows = []
    for e in exp:
        m = e["tilt_mag_mrad"]
        curve, j = curve_at(m)
        k = int(np.argmin(abs(t - e["thickness_A"])))
        dIdt = np.gradient(curve, t)[k]
        dIdm = (phm[A[j + 1]][k] - phm[A[j]][k]) / (mags[j + 1] - mags[j])
        rows.append({"name": e["name"], "tilt_mag_mrad": m, "t_bott": e["thickness_A"], "I_rel": e["I_rel"],
                     "t_guess": invert(t, curve, e["I_rel"]),
                     "delta": float(np.interp(e["thickness_A"], t, curve) - e["I_rel"]),
                     "dt_per_mrad": float(-dIdm / dIdt) if dIdt else float("nan"), "dI_per_100A": float(dIdt * 100)})
    deltas = np.array([r["delta"] for r in rows])
    for i, r in enumerate(rows):
        curve, _ = curve_at(r["tilt_mag_mrad"])
        r["t_calibrated_loo"] = invert(t, curve - np.delete(deltas, i).mean(), r["I_rel"])
        for key, mk, fc in (("t_guess", "o", "none"), ("t_calibrated_loo", "o", None)):
            tg = r[key]
            a3.plot(r["t_bott"], tg if np.isfinite(tg) else 1250, mk if np.isfinite(tg) else "^", ms=7,
                    color=col(r["tilt_mag_mrad"]), mfc=fc or col(r["tilt_mag_mrad"]), mec="black", mew=0.6)
    err = np.array([r["t_calibrated_loo"] - r["t_bott"] for r in rows])
    calib = {"delta_mean": float(deltas.mean()), "delta_sd": float(deltas.std()),
             "loo_median_abs_err_A": float(np.nanmedian(abs(err))), "loo_rms_err_A": float(np.sqrt(np.nanmean(err ** 2))),
             "loo_rel_rms": float(np.sqrt(np.nanmean((err / np.array([r["t_bott"] for r in rows])) ** 2)))}
    lim = [0, 1250]
    a3.plot(lim, lim, color="#888", lw=1)
    a3.set_xlim(lim); a3.set_ylim(lim)
    a3.set_xlabel("round-7 BOTT thickness [Å]"); a3.set_ylabel("thickness from I_BF (phonon curve at |tilt|) [Å]")
    a3.set_title(f"(d) I_BF thickness vs BOTT. Open: raw; filled: offset {deltas.mean():.3f} calibrated (LOO rms {calib['loo_rms_err_A']:.0f} Å)", fontsize=9, loc="left")
    for x in (a0, a1, a2):
        x.set_xlabel("thickness [Å]"); x.set_ylabel(f"I_BF({a.radius:g}) / vacuum")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    out = {"radius_mrad": a.radius, "thickness_A": t.tolist(), "tilts": tilts, "phonon_mean": phm.tolist(),
           "phonon_std": phs.tolist(), "static": st[0].tolist(), "calibration": calib, "datasets": rows}
    json.dump(out, open(a.json, "w"))
    for r in rows:
        print(f"{r['name']} |tilt| {r['tilt_mag_mrad']:5.1f} t_bott {r['t_bott']:6.0f}  I_rel {r['I_rel']:.3f}  "
              f"t_guess {r['t_guess']:7.0f}  t_cal {r['t_calibrated_loo']:6.0f}  dI/100A {r['dI_per_100A']:+.4f}  dt/dtilt {r['dt_per_mrad']:+7.1f} A/mrad")
    print(calib)


if __name__ == "__main__":
    main()
