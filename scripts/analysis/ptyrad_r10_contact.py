"""Round-10 contact figure and readout table: every thin dataset's PtyRAD reconstruction at its BOTT tilt.

One cell per dataset: the depth-summed phase (the line marks the cut) above the xz section (phase along x against depth,
averaged over 3 rows through atom columns). Dashed lines: PtyRAD's thickness (ptyrad_r10_readout.py). Bar at the right edge:
the BOTT thickness on the same centre. Titles: BOTT tilt, BOTT and PtyRAD thickness, residual lean.

    python scripts/analysis/ptyrad_r10_contact.py --root DIR_OF_RUNS --runs runs.json --out contact.png --json r10.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
BOTT_C, PTY_C, CUT_C = "#f47230", "#257de0", "#f2a600"


def cut_row(zs, half):
    """Row, near the field centre, through the strongest line of columns."""
    cy = zs.shape[0] // 2
    rows = zs[cy - half // 2:cy + half // 2].std(1) ** 2 + (zs[cy - half // 2:cy + half // 2].mean(1) - zs.mean()) ** 2
    return cy - half // 2 + int(np.argmax(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="one directory per run label")
    ap.add_argument("--runs", required=True, help="runs.json from make_ptyrad_r10.py")
    ap.add_argument("--iter", type=int, help="checkpoint iteration (default: the last)")
    ap.add_argument("--width-A", type=float, default=30.0)
    ap.add_argument("--per-row", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from _style import TEXT, plt, setup
    from ptyrad_r10_readout import load, readout
    from ptyrad_r8_compare import log_losses
    runs = json.load(open(a.runs))
    rows = []
    for r in runs:
        pat = f"{a.root}/{r['label']}/*/model_iter{'%04d' % a.iter if a.iter else '*'}.hdf5"
        found = sorted(glob.glob(pat))
        if not found:
            print(f"{r['label']}: no model", flush=True)
            continue
        obj, dx, dz = load(found[-1])
        L = log_losses(Path(a.root) / r["label"])
        rd = readout(obj, dx, dz)
        row = {"name": r["label"], "model": found[-1], "iter": int(found[-1][-9:-5]), "bott_tilt_mrad": r["tilt"],
               "bott_thickness_A": r["thickness_A"], "c10_mid_A": r["fit"]["aberrations_mid"]["C10"],
               "loss": L.get(int(found[-1][-9:-5])), "losses": L, "dx_A": dx, "dz_A": dz, **rd}
        rows.append((row, obj))
        print(f"{r['label']}: iter {row['iter']} loss {row['loss']}  BOTT {r['thickness_A']:.0f} A  PtyRAD "
              f"{rd['thickness_A']:.0f} A {rd['top_A']:.0f}-{rd['bottom_A']:.0f} (std FWHM {rd['thickness_std_fwhm_A']:.0f}) "
              f"{'' if rd['contained'] else 'TOUCHES ' + '+'.join(rd['touches'])}  lean ({rd['lean_mrad'][0]:+.2f}, "
              f"{rd['lean_mrad'][1]:+.2f})", flush=True)
    json.dump([r for r, _ in rows], open(a.json, "w"), indent=1)
    if not rows:
        return

    setup()
    plt.rcParams["figure.constrained_layout.use"] = False
    nc, nr = a.per_row, int(np.ceil(len(rows) / a.per_row))
    cw, ih, sh, th, gap = 3.0, 3.0, 2.3, 0.72, 0.34                      # cell width, sum / section / title heights (in)
    W, H = nc * cw + (nc - 1) * 0.3 + 0.9, nr * (ih + sh + th + gap) + 0.9
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    for k, (row, obj) in enumerate(rows):
        i, j = divmod(k, nc)
        x0, y0 = 0.55 + j * (cw + 0.3), 0.85 + i * (ih + sh + th + gap)
        dx, dz, box = row["dx_A"], row["dz_A"], row["box_A"]
        z0, z1 = int(row["top_A"] // dz), int(np.ceil(row["bottom_A"] / dz))
        zs = obj[z0:z1].sum(0)
        half = min(int(a.width_A / dx), *zs.shape) // 2
        cy, cx = zs.shape[0] // 2, zs.shape[1] // 2
        ry = cut_row(zs, half)
        sub = zs[cy - half:cy + half, cx - half:cx + half]
        w = sub.shape[1] * dx
        a0 = axes(x0, y0 + th, cw, ih)
        a0.imshow(sub, cmap="gray", extent=[0, w, w, 0], aspect="auto",
                  vmin=np.percentile(sub, 0.5), vmax=np.percentile(sub, 99.8))
        a0.axhline((ry - cy + half) * dx, color=CUT_C, lw=0.9)
        a0.set_xticks([]), a0.set_yticks([])
        sec = obj[:, ry - 1:ry + 2, cx - half:cx + half].mean(1)
        a1 = axes(x0, y0 + th + ih + 0.04, cw, sh)
        a1.imshow(sec, cmap="gray", aspect="auto", extent=[0, w, box, 0],
                  vmin=np.percentile(sec, 1), vmax=np.percentile(sec, 99.7))
        for zz in (row["top_A"], row["bottom_A"]):
            a1.axhline(zz, color=PTY_C, lw=1.2, ls="--")
        mid, tb = 0.5 * (row["top_A"] + row["bottom_A"]), row["bott_thickness_A"]
        a1.plot([0.975 * w] * 2, [mid - tb / 2, mid + tb / 2], color=BOTT_C, lw=4, solid_capstyle="butt")
        a1.set_xticks([])
        a1.set_yticks([0, box / 2, box])
        a1.tick_params(labelsize=7)
        if j and box == rows[k - j][0]["box_A"]:                # its own labels if the box differs from the row's first
            a1.set_yticklabels([])
        elif not j:
            a1.set_ylabel("depth (Å)", fontsize=8)
        for x in (a0, a1):
            for s in x.spines.values():
                s.set_visible(False)
        ty, tx = row["bott_tilt_mrad"]
        ly, lx = row["lean_mrad"]
        mark = "" if row["contained"] else "≥ "
        fig.text(x0 / W, 1 - y0 / H, row["name"][1:], fontsize=11, weight="bold", va="top", color=TEXT)
        fig.text(x0 / W, 1 - (y0 + 0.22) / H,
                 f"tilt ({ty:+.1f}, {tx:+.1f}) mrad,  lean ({ly:+.2f}, {lx:+.2f})\n"
                 f"thickness: BOTT {tb:.0f} Å,  PtyRAD {mark}{row['thickness_A']:.0f} Å", fontsize=8, va="top", color=TEXT,
                 linespacing=1.35)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=CUT_C, lw=1.2, label="where the section is cut"),
                        Line2D([], [], color=PTY_C, lw=1.2, ls="--", label="PtyRAD thickness"),
                        Line2D([], [], color=BOTT_C, lw=4, label="BOTT thickness, same centre")],
               loc="upper left", bbox_to_anchor=(0.45 / W, 1 - 0.36 / H), ncol=3, fontsize=8.5, frameon=False,
               borderaxespad=0)
    fig.text(0.55 / W, 1 - 0.1 / H, f"PtyRAD at the BOTT tilt: depth-summed phase (top, {a.width_A:.0f} Å) and xz section "
             "(bottom). Tilt and lean are (y, x) in mrad.", fontsize=10.5, va="top", color=TEXT)
    fig.savefig(a.out, dpi=110, bbox_inches=None)
    print(f"{len(rows)} reconstructions -> {a.out}")


if __name__ == "__main__":
    main()
