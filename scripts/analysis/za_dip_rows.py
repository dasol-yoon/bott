"""Can the zone-axis absorption dip be seen in the experimental pattern alone? Exp, sim and difference, one row per dataset.

For each chosen dataset (the pass with the lowest loss of a session survey), the experiment is reloaded through the
fit's own config, so crop, centre, mrad/px and vacuum are those of the fit. Columns:

    exp / vacuum     the measured pattern over the (dose-scaled) vacuum, normalised to its median inside the BF disk
    sim / vacuum     the BOTT best-fit simulation, the same normalisation
    sim - exp        (sim - exp) / max(exp), as in the round-8 overlay figure

Columns 1-2 share one colour range around 1 (--ratio), so a dip of a few percent shows; outside the BF disk is grey.
Markers: green circle = zone axis of the BOTT tilt; orange + = bf_dip on the experimental pattern (the estimator a BO
start would use). Row titles give the dip magnitude bf_dip measures on the experiment, (median - minimum) / median
of the smoothed ratio, and its distance to the BOTT zone axis.

    python scripts/analysis/za_dip_rows.py --results R/session_20260909_r7 R/..._wide R/..._thick \
        --only s1758 s1910 s1857 s1816 s1818 --out za_dip_rows.png --json za_dip_rows.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "survey"))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def disk_ratio(img, vac, center, R, margin=1.0):
    """img / vac inside the BF disk (radius R - margin), normalised to its median there; NaN outside."""
    rr, cc = np.indices(img.shape)
    m = (np.hypot(rr - center[0], cc - center[1]) <= R - margin) & (vac > 0.5 * vac.max())
    q = np.full(img.shape, np.nan)
    q[m] = img[m] / vac[m]
    return q / np.nanmedian(q), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--only", nargs="+", required=True, help="dataset names in row order, e.g. s1758 s1910")
    ap.add_argument("--ratio", type=float, default=0.12, help="colour range 1 +- ratio for exp/vac and sim/vac")
    ap.add_argument("--diff", type=float, default=0.1, help="colour range +- diff for (sim - exp) / max(exp)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    import torch
    from bott import laue, zone_axis
    from session_followup import collect_passes, merge_rows
    from session_init_estimators import load
    from _style import plt, setup
    rows = {r["name"]: r for r in merge_rows(collect_passes(a.results, a.trial))}
    setup()
    n = len(a.only)
    fig, axs = plt.subplots(n, 3, figsize=(8.4, 2.75 * n + 1.0), layout="constrained")
    axs = np.atleast_2d(axs)
    t = np.linspace(0, 2 * np.pi, 200)
    cmap_ratio = plt.get_cmap("magma").copy()
    cmap_ratio.set_bad("#d9d9d9")
    table = []
    for k, name in enumerate(a.only):
        r = rows[name]
        run = Path(r["checkpoint"]).parent
        e = load(run, a.trial)
        meta = torch.load(run / f"trial_{a.trial}.pt", weights_only=False)["meta"]
        cen = tuple(meta["exp_info"]["center_in_crop"])
        mpp = float(meta["mrad_per_px"])
        d = np.load(run / f"trial_{a.trial}_best.npz")
        exp, sim = np.asarray(d["target"], float), np.asarray(d["sim"], float)
        vac = np.asarray(e.vacuum, float)
        assert vac.shape == exp.shape, (vac.shape, exp.shape)
        assert np.allclose(cen, e.center_px, atol=0.5), (cen, e.center_px)
        R = 30.0 / mpp
        qe, _ = disk_ratio(exp, vac, cen, R)
        qs, _ = disk_ratio(sim, vac, cen, R)
        diff = (sim - exp) / exp.max()
        pos, info = zone_axis.bf_dip(e.pattern, e.vacuum, e.center_px, R)
        dip_px = (cen[0] + pos[0], cen[1] + pos[1])
        b = (cen[0] + laue.SIGN * r["tilt_y_mrad"] / mpp, cen[1] + laue.SIGN * r["tilt_x_mrad"] / mpp)
        err = float(np.hypot(dip_px[0] - b[0], dip_px[1] - b[1]) * mpp)
        tilt = float(np.hypot(r["tilt_y_mrad"], r["tilt_x_mrad"]))
        inside = bool(np.hypot(b[0] - cen[0], b[1] - cen[1]) * mpp < 30.0)
        table.append({"name": name, "thickness_A": r["thickness_A"], "tilt_mag_mrad": tilt, "za_inside_disk": inside,
                      "exp_dip": info["dip"], "exp_dip_z": info["z"], "dip_to_bott_mrad": err})
        for j, (img, kw) in enumerate(((qe, dict(cmap=cmap_ratio, vmin=1 - a.ratio, vmax=1 + a.ratio)),
                                       (qs, dict(cmap=cmap_ratio, vmin=1 - a.ratio, vmax=1 + a.ratio)),
                                       (diff, dict(cmap="RdBu_r", vmin=-a.diff, vmax=a.diff)))):
            ax = axs[k, j]
            im = ax.imshow(img, **kw)
            ax.plot(cen[1] + R * np.cos(t), cen[0] + R * np.sin(t), color="#555555", lw=0.6, ls="--")
            ax.plot(b[1], b[0], "o", ms=10, mfc="none", mec="#1a7f37", mew=1.8)
            if j == 0:
                ax.plot(dip_px[1], dip_px[0], "+", ms=11, color="#f0a020", mew=2.0)
            ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(img.shape[0] - 0.5, -0.5)
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.set_title(("exp / vacuum", "sim / vacuum (BOTT fit)", "(sim − exp) / max(exp)")[j], fontsize=9)
        axs[k, 0].set_ylabel(f"{name[1:]}: {r['thickness_A']:.0f} Å, |tilt| {tilt:.0f} mrad\n"
                             f"exp dip {100 * info['dip']:.1f} % (z {info['z']:.1f}), "
                             f"{err:.1f} mrad from BOTT" + ("" if inside else "\nzone axis outside the disk"),
                             fontsize=7.5)
    for cols, lab in (([0, 1], f"pattern / vacuum, over its median in the disk: 1 ± {a.ratio:g}"),
                      ([2], f"(sim − exp) / max(exp): ± {a.diff:g}")):
        cb = fig.colorbar(axs[0, cols[0]].images[0], ax=axs[:, cols].ravel().tolist(), location="bottom",
                          fraction=0.025, pad=0.01, aspect=30)
        cb.set_label(lab, fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.suptitle("Zone-axis absorption dip: green ○ BOTT zone axis, orange + bf_dip on the experiment; dashed: BF disk",
                 fontsize=8.5)
    fig.savefig(a.out, dpi=130)
    json.dump(table, open(a.json, "w"), indent=1)
    for row in table:
        print(row)


if __name__ == "__main__":
    main()
