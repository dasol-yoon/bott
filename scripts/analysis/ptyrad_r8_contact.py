"""Contact sheet of PtyRAD depth sums: round 7 against the round-8 variants, one row per dataset.

Round 7 (session survey, 128 x 128 scan, 128 px probe window, C10 40 A, dz 10 A) and the round-8 targeted runs
(64 x 64 sub-scan, see ptyrad_r8_compare.py), all at iteration 100 and at the BOTT tilt unless the variant says
otherwise. Each panel: depth-summed phase over a 30 A field at the centre of the scanned area, its own grey scale.
Titles: variant, final loss (round 8 only: the round-7 scan is different, so its loss is not comparable).
The round-8 default variant ("round 8") is framed.

    python scripts/analysis/ptyrad_r8_contact.py --r7 ~/bott-runs/ptyrad/session_r7_b1 ... --r8 ~/bott-runs/ptyrad/r8 \
        --compare r8_ptyrad.json --out r8_contact.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))

VARIANTS = [("r8", "round 8"), ("r8_esttilt", "estimator tilt"), ("c10tpl", "C10 = 40 Å"),
            ("c10mid100", "C10 comb peak"), ("r8_c10mid200", "C10 comb peak"), ("w128", "128 px window"),
            ("zr1", "z-recenter from 1"), ("r7set", "round-7 settings")]


def centre_crop(zs, dx, width_A):
    h = min(int(width_A / dx), *zs.shape) // 2
    cy, cx = zs.shape[0] // 2, zs.shape[1] // 2
    return zs[cy - h:cy + h, cx - h:cx + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r7", nargs="+", required=True, help="round-7 PtyRAD dirs, later ones win")
    ap.add_argument("--r8", required=True)
    ap.add_argument("--compare", required=True, help="r8_ptyrad.json from ptyrad_r8_compare.py")
    ap.add_argument("--width-A", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    from ptyrad_r8_compare import latest_model, profile
    from ptyrad_session_sections import latest_models
    cmp_ = {r["label"]: r for r in json.load(open(a.compare))}
    names = sorted({lab.split("_")[0] for lab in cmp_})
    r7 = latest_models(a.r7)
    grid = []
    for n in names:
        cells = [("round 7", r7.get(n), None, cmp_.get(f"{n}_r8", {}).get("thickness_bott"))]
        for suf, title in VARIANTS:
            lab = f"{n}_{suf}"
            if lab in cmp_:
                cells.append((title, latest_model(Path(a.r8) / lab), cmp_[lab].get("loss_last"), None))
        grid.append((n, cells))
    nc = max(len(c) for _, c in grid)
    setup()
    fig, axs = plt.subplots(len(grid), nc, figsize=(1.9 * nc, 2.2 * len(grid) + 0.6))
    for ax in axs.flat:
        ax.set_axis_off()
    for i, (n, cells) in enumerate(grid):
        for j, (title, model, loss, t_bott) in enumerate(cells):
            ax = axs[i, j]
            if model is None:
                continue
            p = profile(model)
            sub = centre_crop(p["zsum"], p["dx"], a.width_A)
            ax.imshow(sub, cmap="gray", extent=[0, sub.shape[1] * p["dx"], sub.shape[0] * p["dx"], 0])
            ax.set_axis_on(); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if title == "round 8":
                ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#2a6fdb", lw=3,
                                           clip_on=False))
            head = f"{n[1:]}  BOTT {t_bott:.0f} Å\nround 7" if j == 0 and t_bott else title
            ax.set_title(head + ("" if loss is None else f"\nloss {loss:.4f}"), fontsize=7, loc="left")
    fig.suptitle(f"PtyRAD depth-summed phase, iteration 100, {a.width_A:.0f} Å field. Round 7: 128×128 scan, "
                 "128 px window, C10 40 Å. Round 8: 64×64 sub-scan; framed = the round-8 default", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()), h_pad=0.8, w_pad=0.4)
    fig.savefig(a.out, dpi=120)
    print(a.out)


if __name__ == "__main__":
    main()
