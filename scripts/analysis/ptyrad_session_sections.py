"""PtyRAD session check: depth-summed phase and depth cross-sections of every reconstruction, to judge whether the
fixed input tilt and the object depth were right.

Each set gets three panels:
  * depth sum of the object phase over the scanned area (the lines mark where the sections are cut);
  * xz section: phase along x against depth z, averaged over a 3-pixel band of rows through atom columns;
  * yz section: the same along y.
With the right tilt the atom columns run vertically through the specimen in both sections; a residual tilt makes
them lean (lean = lateral shift / depth, so a 1 mrad error over 300 A is a 0.3 A shift, two pixels at dx 0.15 A).
The dashed lines bracket the FWHM of the per-slice phase contrast (PtyRAD's thickness); the solid ticks on the
right show the BOTT thickness centred on the same middle. The title gives the input tilt, PtyRAD's residual lean
(Theil-Sen, scripts/calibrate/mep_reference.py) and theta from the 004 reflection.

When a set has reconstructions in several batch directories, the last directory given wins (a later batch was
rerun with a better tilt or depth).

    python scripts/analysis/ptyrad_session_sections.py --ptyrad-dir P/session_r7_b1 P/session_r7_b2d P/session_r7_b3w \
        --bott-json summary.json --out ptyrad_sections.png
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "calibrate"))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))


def latest_models(dirs, it=100):
    found = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"s*/*/model_iter{it:04d}.hdf5")):
            found[f.parents[1].name] = f
    return dict(sorted(found.items()))


def load(model, margin=10):
    with h5py.File(model, "r") as ck:
        dx = float(ck["model_attributes"]["dx"][()])
        dz = float(np.asarray(ck["optimizable_tensors"]["slice_thickness"][()]).ravel()[0])
        objp = np.asarray(ck["optimizable_tensors"]["objp"]).sum(0)
        npix = ck["optimizable_tensors"]["probe"].shape[-1]
        pos = np.asarray(ck["model_attributes"]["crop_pos"]) + npix // 2
    r0, r1 = pos[:, 0].min() + margin, pos[:, 0].max() - margin
    c0, c1 = pos[:, 1].min() + margin, pos[:, 1].max() - margin
    return objp[:, r0:r1, c0:c1], dx, dz


def sections(crop, width_px=200, band=1):
    """Row and column through the strongest atom contrast of the depth sum, and the two depth sections."""
    zs = crop.sum(0)
    zs = zs - zs.mean()
    ny, nx = zs.shape
    cy, cx = ny // 2, nx // 2
    h = min(width_px, ny, nx) // 2
    win = slice(cy - h, cy + h), slice(cx - h, cx + h)
    rows = zs[win[0], win[1]].sum(1)                       # a row through a line of columns has the largest sum
    cols = zs[win[0], win[1]].sum(0)
    ry = cy - h + int(np.argmax(rows))
    cx_ = cx - h + int(np.argmax(cols))
    xz = crop[:, ry - band:ry + band + 1, win[1]].mean(1)  # (Nz, width)
    yz = crop[:, win[0], cx_ - band:cx_ + band + 1].mean(2)
    return zs, win, ry, cx_, xz, yz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptyrad-dir", nargs="+", required=True)
    ap.add_argument("--bott-json", help="session_followup summary --json output (BOTT thickness per set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-A", type=float, default=30.0, help="lateral width of the sections")
    ap.add_argument("--per-row", type=int, default=3)
    a = ap.parse_args()
    from mep_reference import analyse
    from _style import plt, setup
    bott = {r["name"]: r for r in json.load(open(a.bott_json))} if a.bott_json else {}
    models = latest_models(a.ptyrad_dir)
    setup()
    n = len(models)
    nr = int(np.ceil(n / a.per_row))
    fig, axs = plt.subplots(nr, 3 * a.per_row, figsize=(6.2 * a.per_row, 3.3 * nr),
                            gridspec_kw={"width_ratios": [1, 1.4, 1.4] * a.per_row})
    axs = np.atleast_2d(axs)
    for ax in axs.flat:
        ax.set_axis_off()
    for k, (name, f) in enumerate(models.items()):
        crop, dx, dz = load(f)
        res, _ = analyse(f)
        params = yaml.safe_load((f.parent / f"params_{name}.yaml").read_text()) if (f.parent / f"params_{name}.yaml").exists() else None
        tilt_in = params["init_params"]["tilt_params"]["init_tilts"][0] if params else [np.nan, np.nan]
        zs, win, ry, cx, xz, yz = sections(crop, width_px=int(a.width_A / dx))
        std = crop.reshape(len(crop), -1).std(1)
        idx = np.flatnonzero(std >= 0.5 * std.max())
        z0, z1 = idx[0] * dz, (idx[-1] + 1) * dz
        zmid = 0.5 * (z0 + z1)
        r, c = divmod(k, a.per_row)
        a0, a1, a2 = axs[r, 3 * c], axs[r, 3 * c + 1], axs[r, 3 * c + 2]
        for x in (a0, a1, a2):
            x.set_axis_on()
            x.tick_params(labelsize=6.5)
        sub = zs[win[0], win[1]]
        a0.imshow(sub, cmap="gray", extent=[0, sub.shape[1] * dx, sub.shape[0] * dx, 0])
        a0.axhline((ry - win[0].start) * dx, color="#e8a33d", lw=0.8)
        a0.axvline((cx - win[1].start) * dx, color="#2a9df4", lw=0.8)
        a0.set_title(f"{name[1:]}  depth sum", fontsize=8, loc="left")
        a0.set_xlabel("x (Å)", fontsize=7)
        nz = crop.shape[0]
        for x, sec, lab, col in ((a1, xz, "x", "#e8a33d"), (a2, yz, "y", "#2a9df4")):
            x.imshow(sec, cmap="gray", aspect="auto", extent=[0, sec.shape[1] * dx, nz * dz, 0])
            for zz in (z0, z1):
                x.axhline(zz, color=col, lw=0.8, ls="--")
            tb = bott.get(name, {}).get("thickness_A")
            if tb:
                for zz in (zmid - tb / 2, zmid + tb / 2):
                    x.plot([sec.shape[1] * dx * 0.97, sec.shape[1] * dx], [zz, zz], color="#d1495b", lw=2.0)
            x.set_xlabel(f"{lab} (Å)", fontsize=7)
            x.set_ylabel("z (Å)", fontsize=7)
        tb = bott.get(name, {}).get("thickness_A")
        th = res["inplane_rotation_deg"]
        odd = not (90.0 <= th <= 97.0)                     # the session sits at 93-94.5 deg; outside = readout failed
        a1.set_title(f"xz · input tilt ({tilt_in[0]:+.1f}, {tilt_in[1]:+.1f}) mrad\n"
                     f"lean ({res['tilt_y_mrad']:+.2f}, {res['tilt_x_mrad']:+.2f}) mrad", fontsize=7, loc="left")
        a2.set_title(f"yz · FWHM {res['thickness_fwhm_A']:.0f} Å" + (f" (BOTT {tb:.0f})" if tb else "")
                     + f"\nθ004 {th:.1f}°" + (" (readout failed)" if odd else "") + f" · {nz}×{dz:.0f} Å",
                     fontsize=7, loc="left", color="#c0392b" if odd else "black")
        print(f"{name}: lean ({res['tilt_y_mrad']:+.2f}, {res['tilt_x_mrad']:+.2f}) FWHM {res['thickness_fwhm_A']:.0f} "
              f"theta {res['inplane_rotation_deg']:.2f}  <- {f}", flush=True)
    fig.suptitle("PtyRAD reconstructions with the BOTT tilt held fixed. Depth sum (orange/blue lines = where the xz/yz "
                 "sections are cut), then xz and yz phase sections against depth.\nDashed: PtyRAD FWHM thickness; red "
                 "ticks: BOTT thickness on the same centre. Vertical columns in both sections = the input tilt is right.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3.3 * nr)))
    fig.savefig(a.out, dpi=100)
    print(f"{n} reconstructions -> {a.out}")


if __name__ == "__main__":
    main()
