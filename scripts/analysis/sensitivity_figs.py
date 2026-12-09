"""Figures for the round-9 PACBED sensitivity study (scripts/synthetic/pacbed_sensitivity.py outputs).

  python scripts/analysis/sensitivity_figs.py sens_250.npz sens_500.npz --out docs/reports/<dir>/figs

Writes sens_loss_curves.png (loss against each single-parameter offset), sens_maps.png (difference patterns at one
offset each, one row per thickness, one colour range per row) and sens_coupling.png (tilt-offset grids with the
thickness profiled: best loss, best thickness and the loss over tilt_y x thickness), plus sens_summary.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import _style
from _style import plt

ABERR = ["C10", "C12", "C21", "C23"]


def load(p):
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    for k in ("C_aberrations", "P_aberrations"):
        if k in d:
            d[k] = json.loads(str(d[k]))
    return d


def curves(runs, out):
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.0), constrained_layout=True)
    for ax, (name, unit) in zip(axs, [("tilt_y", "mrad"), ("tilt_x", "mrad"), ("thickness", "Å")]):
        for c, r in zip(_style.SERIES, runs):
            v, l = r[f"loss_{name}"]
            o = np.argsort(np.r_[v, 0.0])
            ax.plot(np.r_[v, 0.0][o], np.r_[l, 0.0][o], color=c, marker="o", ms=4,
                    label=f"{r['meta']['thickness_A']:.0f} Å")
        ax.set_xlabel(f"Δ {name.replace('_', ' ')} ({unit})")
        ax.set_title(f"{name.replace('_', ' ')}")
        ax.axhline(0, color=_style.GRID, lw=1, zorder=0)
    axs[0].set_ylabel("BOTT loss vs the unperturbed pattern")
    axs[0].legend(title="thickness")
    ax = axs[3]
    for c, r in zip(_style.SERIES, runs):
        mx = [float(np.max(np.abs(r[f"loss_{k}"][1]))) for k in ABERR]
        ax.plot(range(len(ABERR)), mx, color=c, marker="o", ms=5, ls="none", label=f"{r['meta']['thickness_A']:.0f} Å, static")
        if "P_aberrations" in r:                  # frozen phonons: C10 +-200, C12 200, C21 4000, C23 4000
            pa = r["P_aberrations"]
            by = {}
            for (k, _), l in zip(pa["set"], pa["loss"]):
                by[k] = max(by.get(k, 0.0), l)
            ax.plot(range(len(ABERR)), [by.get(k, np.nan) for k in ABERR], color=c, marker="o", ms=6, ls="none",
                    mfc="white", mew=1.6, label=f"{r['meta']['thickness_A']:.0f} Å, phonons (4 configs)")
        ax.axhline(float(r["loss_tilt_y"][1][list(r["loss_tilt_y"][0]).index(0.25)]), color=c, ls=":", lw=1.2)
    ax.set_xticks(range(len(ABERR)), [f"{k}\n≤{max(abs(np.asarray(runs[0][f'loss_{k}'][0]))):g} Å" for k in ABERR])
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_ylim(-1e-7, 1.0)
    ax.set_title("aberrations: largest loss over the scan")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.1), fontsize=7.5)
    ax.text(0.02, 0.97, "dotted: a 0.25 mrad tilt_y step", transform=ax.transAxes, va="top", color=_style.TEXT2, fontsize=8)
    fig.savefig(out / "sens_loss_curves.png")
    plt.close(fig)


def maps(runs, out):
    cols = [("tilt_y", "Δ tilt y {} mrad"), ("thickness", "Δ thickness {} Å"), ("C10", "C10 {} Å"),
            ("C12", "C12 {} Å"), ("C21", "C21 {} Å")]
    fig, axs = plt.subplots(len(runs), len(cols) + 1, figsize=(2.3 * (len(cols) + 1), 2.45 * len(runs)),
                            constrained_layout=True, squeeze=False)
    for row, r in zip(axs, runs):
        base = np.squeeze(r["base"])
        row[0].imshow(np.log10(np.clip(base, base.max() * 1e-4, None)), cmap=_style.SEQ.reversed())
        row[0].set_title(f"pattern (log), t = {r['meta']['thickness_A']:.0f} Å")
        vmax = max(float(np.abs(np.squeeze(r[f"map_{k}"])).max()) for k, _ in cols[:2])
        for ax, (k, lab) in zip(row[1:], cols):
            d = np.squeeze(r[f"map_{k}"])
            im = ax.imshow(d, cmap=_style.DIV, vmin=-vmax, vmax=vmax)
            ax.set_title(lab.format(f"{r['meta']['maps'][k]:+g}") + f"\nmax |Δ| {np.abs(d).max() / base.max():.1e}")
        fig.colorbar(im, ax=row[-1], shrink=0.8, label="Δ intensity")
        for ax in row:
            ax.set_xticks([]), ax.set_yticks([])
    fig.savefig(out / "sens_maps.png")
    plt.close(fig)


def coupling(runs, out):
    fig, axs = plt.subplots(len(runs), 3, figsize=(11, 3.3 * len(runs)), constrained_layout=True, squeeze=False)
    for row, r in zip(axs, runs):
        if "B_loss_min" not in r:
            continue
        t0, off = r["meta"]["thickness_A"], r["B_offsets"]
        e = [off[0], off[-1], off[0], off[-1]]
        im = row[0].imshow(r["B_loss_min"], origin="lower", extent=e, cmap=_style.SEQ)
        fig.colorbar(im, ax=row[0], label="loss (thickness profiled)")
        row[0].set_title(f"t = {t0:.0f} Å: best loss (t profiled)")
        dt = r["B_t_best"] - t0
        v = max(float(np.abs(dt).max()), 1.0)
        im = row[1].imshow(dt, origin="lower", extent=e, cmap=_style.DIV, vmin=-v, vmax=v)
        fig.colorbar(im, ax=row[1], label="best thickness − true (Å)")
        row[1].set_title("best thickness − true")
        for ax in row[:2]:
            ax.set_xlabel("Δ tilt x (mrad)"), ax.set_ylabel("Δ tilt y (mrad)")
            _style.mark(ax, 0, 0, "truth")
        th = r["B_thickness"]
        L = r["B_loss_ty_t"]
        im = row[2].imshow(np.log10(L.T + 1e-4), origin="lower", aspect="auto", cmap=_style.SEQ,
                           extent=[off[0], off[-1], th[0], th[-1]])
        fig.colorbar(im, ax=row[2], label="log10 loss")
        row[2].plot(off, th[np.argmin(L, axis=1)], color=_style.SERIES[1], lw=2, label="best thickness")
        row[2].set_ylim(max(th[0], t0 - 150), min(th[-1], t0 + 150))
        row[2].set_xlabel("Δ tilt y (mrad)"), row[2].set_ylabel("thickness (Å)")
        row[2].set_title("loss, tilt y × thickness (tilt x true)")
        row[2].legend(loc="upper right")
    fig.savefig(out / "sens_coupling.png")
    plt.close(fig)


def summary(runs, out):
    s = []
    for r in runs:
        d = {"thickness_A": r["meta"]["thickness_A"], "window_px": r["meta"]["window_px"],
             "loss": {k[5:]: dict(zip(map(float, r[k][0]), map(float, r[k][1]))) for k in r if k.startswith("loss_")}}
        for tag in ("C", "P"):
            if f"{tag}_aberrations" in r:
                d[f"{tag}_aberrations"] = r[f"{tag}_aberrations"]
        if "B_t_best" in r:
            d["B"] = {"offsets": r["B_offsets"].tolist(), "t_best_along_tilt_y": r["B_t_best"][:, 4].tolist(),
                      "t_best_along_tilt_x": r["B_t_best"][4, :].tolist(),
                      "loss_along_tilt_y": r["B_loss_min"][:, 4].tolist(),
                      "loss_along_tilt_x": r["B_loss_min"][4, :].tolist()}
        s.append(d)
    (out / "sens_summary.json").write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _style.setup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted((load(p) for p in a.runs), key=lambda r: r["meta"]["thickness_A"])
    curves(runs, out)
    maps(runs, out)
    coupling(runs, out)
    for d in summary(runs, out):
        print(d["thickness_A"], {k: d[k] for k in d if k.endswith("aberrations")},
              d.get("B", {}).get("t_best_along_tilt_y"))


if __name__ == "__main__":
    main()
