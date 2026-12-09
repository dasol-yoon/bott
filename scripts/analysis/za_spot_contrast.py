"""Contrast of the zone-axis absorption spot in the BF disk against thickness and tilt (frozen-phonon PACBEDs).

The spot is channelling-enhanced (anomalous) absorption: with phonons, electrons channelling along the columns lose
more intensity to TDS at the zone axis. Measured on pattern / vacuum smoothed as in bott.zone_axis.bf_dip (grey
closing 5 px, normalised Gaussian 3 px):

    dip   = (median over the disk - value at the true zone axis) / median   (dip magnitude)
    z     = (median - value at the zone axis) / robust spread over the disk
    rank  = fraction of disk pixels darker than the zone axis (0 = the zone axis is the minimum)

Static patterns are the control (no TDS, no spot). Zone axes closer than margin to the disk edge are skipped.

    python scripts/analysis/za_spot_contrast.py --phonons ph_0-9.npz ph_10-19.npz --static static.npz \
        --out za_spot.png --json za_spot.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def load(files):
    ds = [np.load(f) for f in files]
    w = np.array([float(d["n_configs"]) for d in ds])
    P = sum(wi * d["patterns"].astype(np.float64) for wi, d in zip(w, ds)) / w.sum()
    return P, ds[0]["pattern_thickness_A"], ds[0]["tilts_det"], json.loads(str(ds[0]["meta"]))


def contrast(P, pt, T, R, center, mpp, margin):
    from bott import zone_axis
    out = np.full((len(T), len(pt)), np.nan), np.full((len(T), len(pt)), np.nan), np.full((len(T), len(pt)), np.nan)
    for i, tr in enumerate(T):
        za = center + np.asarray(tr) / mpp
        if np.hypot(*(za - center)) > R - margin:
            continue
        for k in range(1, len(pt)):
            _, info = zone_axis.bf_dip(P[i, k], P[i, 0], center, R)
            s, m = info["smoothed"], info["mask"]
            r, c = np.rint(za).astype(int)
            if not m[r, c]:
                continue
            med = np.median(s[m])
            mad = 1.4826 * np.median(np.abs(s[m] - med)) + 1e-12
            out[0][i, k] = (med - s[r, c]) / med
            out[1][i, k] = (med - s[r, c]) / mad
            out[2][i, k] = float((s[m] < s[r, c]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phonons", nargs="+", required=True)
    ap.add_argument("--static", required=True)
    ap.add_argument("--conv-mrad", type=float, default=30.0)
    ap.add_argument("--margin-px", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    setup()
    mpp, center = 1.0224, np.array([64.0, 64.0])
    R = a.conv_mrad / mpp
    res = {}
    for label, files in (("phonon", a.phonons), ("static", [a.static])):
        P, pt, T, meta = load(files)
        dep, z, rank = contrast(P, pt, T, R, center, mpp, a.margin_px)
        res[label] = {"dip": dep, "z": z, "rank": rank}
    tilts = meta["tilts"]
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (dname, mag, *_r) in enumerate(tilts):
        if np.all(np.isnan(res["phonon"]["dip"][i])):
            continue
        st = dict(color=cmap(min(mag, 40) / 42), ls="-" if dname == "A" else ":", lw=1.6)
        ax[0].plot(pt, 100 * res["phonon"]["dip"][i], label=f"{dname} {mag:.0f}", **st)
        ax[0].plot(pt, 100 * res["static"]["dip"][i], **{**st, "lw": 0.8, "alpha": 0.6, "ls": "--"})
        ax[1].plot(pt, res["phonon"]["z"][i], **st)
        ax[2].plot(pt, 100 * res["phonon"]["rank"][i], **st)
    ax[0].set_ylabel("dip magnitude below the disk median [%]")
    ax[0].set_title("(a) Dip magnitude at the true zone axis (solid phonon, dashed static)", fontsize=9, loc="left")
    ax[1].set_ylabel("z (dip / robust spread)")
    ax[1].set_title("(b) Significance at the true zone axis, phonons", fontsize=9, loc="left")
    ax[2].set_ylabel("% of disk pixels darker than the zone axis")
    ax[2].set_title("(c) Rank: 0 % = the zone axis is the disk minimum", fontsize=9, loc="left")
    for x in ax:
        x.set_xlabel("thickness [Å]")
        x.axhline(0, color="#888", lw=0.6)
    ax[0].legend(fontsize=7, title="dir |tilt| (mrad)", title_fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    json.dump({"thickness_A": pt.tolist(), "tilts": tilts,
               **{f"{lab}_{k}": np.where(np.isnan(v), None, v).tolist() for lab, r in res.items() for k, v in r.items()}},
              open(a.json, "w"))
    for i, (dname, mag, *_r) in enumerate(tilts):
        d = res["phonon"]["dip"][i]
        if np.all(np.isnan(d)):
            print(f"{dname} {mag:4.0f}: zone axis outside the disk interior")
            continue
        sel = [int(np.argmin(abs(pt - t))) for t in (100, 200, 400, 800, 1200)]
        print(f"{dname} {mag:4.0f}: dip % " + " ".join(f"{100 * d[k]:5.1f}" for k in sel)
              + "  static % " + " ".join(f"{100 * res['static']['dip'][i][k]:5.1f}" for k in sel)
              + "  rank % " + " ".join(f"{100 * res['phonon']['rank'][i][k]:4.0f}" for k in sel))


if __name__ == "__main__":
    main()
