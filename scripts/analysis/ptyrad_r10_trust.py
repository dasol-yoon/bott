"""Contact sheet: can a PtyRAD thickness readout be trusted? One column per dataset.

    1  depth-summed phase (the line marks the cut)
    2  the top, middle and bottom 3 nm of the box on one grey scale: a crystal inside the box shows no lattice at the ends
    3  the xz section of the whole box, beside the depth profile of the lattice (ptyrad_r10_readout.depth_profile) with
       the half-maximum depths

    python scripts/analysis/ptyrad_r10_trust.py --json second/r10_200.json --out trust.png 1816 1817 1819 1820 1822
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptyrad_r10_contact import BOTT_C, CUT_C, PTY_C, cut_row
from ptyrad_r10_readout import depth_profile, load

END = 3                    # slices in the end bands


def band(obj, i, half):
    h, w = obj.shape[1] // 2, obj.shape[2] // 2
    return obj[i:i + END].sum(0)[h - half:h + half, w - half:w + half]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="readouts from ptyrad_r10_contact.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdicts", help='JSON {"1816": ["headline", "detail"], ...}')
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    from _style import TEXT, plt, setup
    rows = {r["name"][1:]: r for r in json.load(open(a.json))}
    say = json.load(open(a.verdicts)) if a.verdicts else {}
    setup()
    plt.rcParams["figure.constrained_layout.use"] = False
    cw, gx, left, top = 3.3, 0.45, 0.75, 0.95
    th, ih, bh, sh = 1.12, 3.3, 1.04, 3.0
    W, H = left + len(a.names) * (cw + gx), top + th + ih + 0.36 + bh + 0.36 + sh + 0.55
    fig = plt.figure(figsize=(W, H))
    box0 = None

    def axes(x, y, w, h):
        ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        for s in ax.spines.values():
            s.set_visible(False)
        return ax

    def note(x, y, s, **k):
        fig.text(x / W, 1 - y / H, s, va="top", color=k.pop("color", TEXT), **k)

    note(left, 0.1, "Can the PtyRAD thickness be trusted?  Tilt and lean are (y, x) in mrad", fontsize=12)
    for j, n in enumerate(a.names):
        r = rows[n]
        obj, dx, dz = load(r["model"])
        p, box = depth_profile(obj), len(obj) * dz
        x0, y = left + j * (cw + gx), top
        head, detail = say.get(n, ("", ""))
        ty, tx = r["bott_tilt_mrad"]
        ly, lx = r["lean_mrad"]
        note(x0, y - 0.08, f"{n}   {head}", fontsize=12, weight="bold")
        note(x0, y + 0.19, detail, fontsize=9, linespacing=1.3)
        note(x0, y + 0.58, f"thickness: BOTT {r['bott_thickness_A'] / 10:.1f} nm, PtyRAD {r['thickness_A'] / 10:.1f} nm\n"
             f"tilt ({ty:+.1f}, {tx:+.1f}), lean ({ly:+.1f}, {lx:+.1f})", fontsize=9, linespacing=1.3)
        # 1 depth sum
        y += th
        half = int(15.0 / dx)
        zs = obj[int(r["top_A"] // dz):int(np.ceil(r["bottom_A"] / dz))].sum(0)
        cy, cx = zs.shape[0] // 2, zs.shape[1] // 2
        ry = cut_row(zs, half * 2)
        sub = zs[cy - half:cy + half, cx - half:cx + half]
        w = 2 * half * dx
        ax = axes(x0, y, cw, ih)
        ax.imshow(sub, cmap="gray", extent=[0, w, w, 0], aspect="auto", vmin=np.percentile(sub, 0.5),
                  vmax=np.percentile(sub, 99.8))
        ax.axhline((ry - cy + half) * dx, color=CUT_C, lw=1)
        ax.set_xticks([]), ax.set_yticks([])
        # 2 bands
        y += ih + 0.36
        k = (len(obj) - END) // 2
        hb = int(8.0 / dx)
        mid = band(obj, k, hb)
        lo, hi = np.percentile(mid, 1), np.percentile(mid, 99.7)
        bw = (cw - 0.16) / 3
        for q, (i, name) in enumerate(((0, "top 3 nm"), (k, "middle 3 nm"), (len(obj) - END, "bottom 3 nm"))):
            ax = axes(x0 + q * (bw + 0.08), y, bw, bh)
            ax.imshow(band(obj, i, hb), cmap="gray", vmin=lo, vmax=hi, aspect="auto")
            ax.set_xticks([]), ax.set_yticks([])
            note(x0 + q * (bw + 0.08), y - 0.2, name, fontsize=8.5)
        # 3 section and profile
        y += bh + 0.36
        sw, pw = 0.68 * cw, 0.32 * cw - 0.08
        sec = obj[:, ry - 1:ry + 2, cx - half:cx + half].mean(1)
        ax = axes(x0, y, sw, sh)
        ax.imshow(sec, cmap="gray", aspect="auto", extent=[0, w, box / 10, 0], vmin=np.percentile(sec, 1),
                  vmax=np.percentile(sec, 99.7))
        ax.set_xticks([]), ax.set_yticks(np.arange(0, box / 10 + 1, 10)), ax.tick_params(labelsize=8)
        if j == 0:
            ax.set_ylabel("depth (nm)", fontsize=9)
            box0 = box
        elif box == box0:
            ax.set_yticklabels([])
        bx = axes(x0 + sw + 0.08, y, pw, sh)
        z = (np.arange(len(p)) + 0.5) * dz / 10
        bx.axvline(0, color="#b8b8b4", lw=0.8)
        bx.plot(p, z, color=TEXT, lw=1.6)
        bx.set_ylim(box / 10, 0), bx.set_xlim(-0.12, 1.2), bx.set_yticks([])
        bx.set_xticks([0, 0.5, 1]), bx.set_xticklabels(["0", "½", "1"]), bx.tick_params(labelsize=8)
        for v in (r["top_A"], r["bottom_A"]):
            for q in (ax, bx):
                q.axhline(v / 10, color=PTY_C, lw=1.3, ls="--")
        m, t = 0.5 * (r["top_A"] + r["bottom_A"]), r["bott_thickness_A"]
        bx.plot([1.15] * 2, [(m - t / 2) / 10, (m + t / 2) / 10], color=BOTT_C, lw=4, solid_capstyle="butt")
        note(x0, y - 0.2, "xz section", fontsize=8.5)
        note(x0 + sw + 0.08, y - 0.2, "lattice signal", fontsize=8.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=CUT_C, lw=1.2, label="where the section is cut"),
                        Line2D([], [], color=PTY_C, lw=1.3, ls="--", label="PtyRAD thickness"),
                        Line2D([], [], color=BOTT_C, lw=4, label="BOTT thickness, same centre")],
               loc="upper left", bbox_to_anchor=(left / W, 1 - 0.4 / H), ncol=3, fontsize=9, frameon=False, borderaxespad=0)
    fig.savefig(a.out, dpi=110, bbox_inches=None)
    print(a.out)


if __name__ == "__main__":
    main()
