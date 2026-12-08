"""Quality check of a session survey: every experimental PACBED beside BOTT's simulation at its fitted parameters.

For each set the pass with the lowest loss is used (scripts/survey/session_followup.py merge). Each set is a column
of three panels: experiment, simulation (same log colour scale), and the difference (sim - exp) / max(exp) on a
fixed diverging scale. Titles carry the fit and flags: the pass it came from, a parameter at its bound, and a tilt
beyond ~17.5 mrad where the tilted Fresnel propagator is approximate.

    python scripts/analysis/session_pacbed_fits.py --results R/session_20260909_r7 R/..._wide R/..._thick \
        --trial 0 --out session_pacbed_fits.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "survey"))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))

PASS_TAG = {"session_20260909_r7": "", "session_20260909_r7_wide": "wide tilt", "session_20260909_r7_thick": "t ≤ 1000 Å"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncol", type=int, default=8)
    ap.add_argument("--diff", type=float, default=0.1, help="diverging scale of (sim - exp) / max(exp)")
    a = ap.parse_args()
    from session_followup import collect_passes, merge_rows
    from _style import plt, setup
    rows = merge_rows(collect_passes(a.results, a.trial))
    setup()
    n = len(rows)
    nb = int(np.ceil(n / a.ncol))
    fig, axs = plt.subplots(3 * nb, a.ncol, figsize=(2.05 * a.ncol, 2.2 * 3 * nb))
    for ax in axs.flat:
        ax.set_axis_off()
    for k, r in enumerate(rows):
        d = np.load(Path(r["checkpoint"]).parent / f"trial_{a.trial}_best.npz")
        exp, sim = np.asarray(d["target"], float), np.asarray(d["sim"], float)
        top = exp.max()
        lo = np.log10(max(np.percentile(exp[exp > 0], 1), top * 1e-4))
        b, c = divmod(k, a.ncol)
        ae, as_, ad = axs[3 * b, c], axs[3 * b + 1, c], axs[3 * b + 2, c]
        ae.imshow(np.log10(np.clip(exp, 10 ** lo, None)), cmap="magma", vmin=lo, vmax=np.log10(top))
        as_.imshow(np.log10(np.clip(sim, 10 ** lo, None)), cmap="magma", vmin=lo, vmax=np.log10(top))
        ad.imshow((sim - exp) / top, cmap="RdBu_r", vmin=-a.diff, vmax=a.diff)
        flags = []
        tag = PASS_TAG.get(r["pass"], r["pass"])
        if tag:
            flags.append(tag)
        if r["thickness_A"] > r["t_max_A"] - 5:
            flags.append("t at bound")
        flags += [f"{p.split('_')[0]} at bound" for p in r["at_bound"]]
        if max(abs(r["tilt_y_mrad"]), abs(r["tilt_x_mrad"])) > 17.5:
            flags.append("|tilt| > 17.5")
        ae.set_title(f"{r['name'][1:]}  exp", fontsize=8.5, loc="left")
        as_.set_title(f"sim {r['thickness_A']:.0f} Å, θ {r['inplane_rotation_deg']:.1f}°\n"
                      f"tilt ({r['tilt_y_mrad']:+.1f}, {r['tilt_x_mrad']:+.1f}) mrad", fontsize=7.5, loc="left")
        ad.set_title(f"sim − exp, loss {r['loss']:.2f}" + ("\n" + ", ".join(flags) if flags else ""),
                     fontsize=7.5, loc="left", color="#b5361d" if flags else "black")
    fig.suptitle("Si session 2026-09-09: experimental PACBED (80×80 crop, log scale), BOTT simulation at the fitted "
                 f"(t, tilt, θ) on the same scale, and (sim − exp)/max(exp) on ±{a.diff:g}. Red titles: flags.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.6, w_pad=0.3)
    fig.savefig(a.out, dpi=110)
    print(f"{n} sets -> {a.out}")


if __name__ == "__main__":
    main()
