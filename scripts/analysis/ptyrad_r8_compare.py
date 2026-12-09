"""Round-8 targeted PtyRAD reconstructions: loss against iteration per variant, and depth containment.

For every run directory (ptyrad_work layout: <out>/<label>/<recon dir>/model_iterNNNN.hdf5 and *_ptyrad_log.txt):
    loss at iterations 10 / 25 / 50 / 75 / 100 (Total Loss from the log), last iteration reached;
    depth profile of the object phase (std over the scanned field per slice, session_rerun_check.depth_profile):
    the span above half its baseline-subtracted maximum (the object's FWHM thickness) and whether it touches the top / bottom of the box.
Readouts (theta 004, lean) are skipped in round 8 (user, 2026-12-09).

Figure: per run, the depth-summed phase (30 A field) and the std-vs-depth profile with the box and BOTT thickness.

    python scripts/analysis/ptyrad_r8_compare.py --root ~/bott-runs/ptyrad/r8 --runs runs.json --out r8_ptyrad.png \
        --json r8_ptyrad.json
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
ITERS = (10, 25, 50, 75, 100)


def log_losses(run_dir):
    logs = sorted(glob.glob(str(Path(run_dir) / "*" / "*_ptyrad_log.txt")))
    out = {}
    if not logs:
        return out
    for line in open(logs[-1], errors="ignore"):
        m = re.search(r"Iter: (\d+), Total Loss: ([0-9.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def latest_model(run_dir):
    ms = sorted(glob.glob(str(Path(run_dir) / "*" / "model_iter*.hdf5")))
    return ms[-1] if ms else None


def profile(model, margin=10):
    import h5py
    with h5py.File(model, "r") as ck:
        dz = float(np.asarray(ck["optimizable_tensors"]["slice_thickness"][()]).ravel()[0])
        dx = float(ck["model_attributes"]["dx"][()])
        objp = np.asarray(ck["optimizable_tensors"]["objp"]).sum(0)
        npix = ck["optimizable_tensors"]["probe"].shape[-1]
        pos = np.asarray(ck["model_attributes"]["crop_pos"]) + npix // 2
    crop = objp[:, pos[:, 0].min() + margin:pos[:, 0].max() - margin, pos[:, 1].min() + margin:pos[:, 1].max() - margin]
    std = crop.reshape(len(crop), -1).std(1)
    # baseline-subtracted half maximum: the slices outside the object are not empty (std ~0.5 of the peak after
    # 100 iterations), so half of the raw maximum spans the whole box
    nrm = (std - std.min()) / (std.max() - std.min())
    idx = np.flatnonzero(nrm >= 0.5)
    return {"zsum": crop.sum(0), "dx": dx, "dz": dz, "std": std, "span": [int(idx[0]), int(idx[-1])],
            "fwhm_A": float((idx[-1] - idx[0] + 1) * dz), "top": bool(nrm[0] >= 0.5), "bottom": bool(nrm[-1] >= 0.5),
            "peak_A": float((np.argmax(std) + 0.5) * dz), "baseline_rel": float(std.min() / std.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--width-A", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from _style import plt, setup
    setup()
    runs = json.load(open(a.runs))
    rows, figs = [], []
    for r in runs:
        d = Path(a.root) / r["label"]
        L = log_losses(d)
        row = {"label": r["label"], "thickness_bott": r["thickness_A"], "last_iter": max(L) if L else 0,
               "loss_last": L[max(L)] if L else None, **{f"loss_{i}": L.get(i) for i in ITERS}}
        m = latest_model(d)
        if m:
            p = profile(m)
            row.update({"model": m, "nlayer": len(p["std"]), "dz": p["dz"], "box_A": len(p["std"]) * p["dz"],
                        "fwhm_A": p["fwhm_A"], "touches_top": p["top"], "touches_bottom": p["bottom"],
                        "peak_A": p["peak_A"], "baseline_rel": p["baseline_rel"]})
            figs.append((r, row, p))
        rows.append(row)
        print(f"{r['label']:22s} iter {row['last_iter']:3d}  " + "  ".join(
            f"{i}:{row[f'loss_{i}']:.4f}" if row[f"loss_{i}"] else f"{i}:  -   " for i in ITERS)
            + (f"  FWHM {row['fwhm_A']:5.0f} / box {row['box_A']:5.0f} A (BOTT {r['thickness_A']:.0f})"
               f"{' TOP' if row['touches_top'] else ''}{' BOTTOM' if row['touches_bottom'] else ''}" if m else ""))
    json.dump(rows, open(a.json, "w"), indent=1)
    if not figs:
        return
    n = len(figs)
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 6.2), squeeze=False)
    for j, (r, row, p) in enumerate(figs):
        z = p["zsum"]
        w = int(round(a.width_A / p["dx"]))
        c0, c1 = (z.shape[0] - w) // 2, (z.shape[1] - w) // 2
        ax[0, j].imshow(z[c0:c0 + w, c1:c1 + w], cmap="gray")
        ax[0, j].set_xticks([]), ax[0, j].set_yticks([])
        ax[0, j].set_title(f"{r['label']}\niter {row['last_iter']}, loss {row['loss_last']:.4f}", fontsize=7)
        zz = (np.arange(len(p["std"])) + 0.5) * p["dz"]
        ax[1, j].plot((p["std"] - p["std"].min()) / (p["std"].max() - p["std"].min()), zz, color="black")
        ax[1, j].axhspan(p["span"][0] * p["dz"], (p["span"][1] + 1) * p["dz"], color="#9cf", alpha=0.4)
        ax[1, j].axhline(r["thickness_A"], color="red", lw=0.8, ls="--")
        ax[1, j].set_ylim(len(p["std"]) * p["dz"], 0)
        ax[1, j].set_xlabel("phase std (min-max norm.)", fontsize=7)
        ax[1, j].set_title(f"FWHM {row['fwhm_A']:.0f} / box {row['box_A']:.0f} Å", fontsize=7)
    ax[1, 0].set_ylabel("depth [Å] (red: BOTT thickness)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)


if __name__ == "__main__":
    main()
