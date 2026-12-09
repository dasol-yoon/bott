"""Zone-axis (tilt-init) estimates for a session of PACBEDs, and the round-7 validation figures.

Input: an npz with ``names`` and ``pats`` (raw 4D means, one per file; scripts/survey/session_followup.py or a quick
h5 mean). For every specimen pattern it fits the BF disk edge (new and legacy half-maximum fit), runs both estimators
(symmetry, laue) with a +-0.1 px centre jitter, and writes a JSON table plus two figures:

    session_zone_axis.png    PACBED grid: BF edge circle, symmetry centre (filled = passes the gate), laue centre
    zone_axis_validation.png jitter stability laue vs symmetry; phonon-simulation error vs tilt; gate statistics

    python scripts/analysis/session_zone_axis.py --npz session_pacbeds.npz --phonons ~/scratch/bott-bench/laue_validation_phonons_patterns.npz \
        --out-dir docs/reports/2026-12-08-bott-round7-report/figures
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

JITTER = [(0, 0), (0.1, 0), (0, 0.1), (-0.1, 0), (0, -0.1)]


def legacy_edge(img, n_rays=360, iterations=3):
    """The pre-round-7 half-maximum edge fit (kept here only to document the failure on tilted patterns)."""
    from scipy import ndimage
    from bott.experiment import _circle_lsq, bf_disk
    r, c = bf_disk(img, 0.2, True)
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    for _ in range(iterations):
        rs = np.linspace(0.7 * r, 1.35 * r, int(16 * r))
        y = c[0] + np.outer(np.sin(ang), rs)
        x = c[1] + np.outer(np.cos(ang), rs)
        v = ndimage.map_coordinates(img, [y.ravel(), x.ravel()], order=1, mode="nearest").reshape(y.shape)
        m_in = (rs > 0.72 * r) & (rs < 0.9 * r)
        coef = np.linalg.lstsq(np.c_[np.ones(m_in.sum()), rs[m_in] - r], v[:, m_in].T, rcond=None)[0]
        half = 0.5 * (coef[0] + np.median(v[:, (rs > 1.1 * r) & (rs < 1.3 * r)], 1))[:, None]
        band = (rs > 0.85 * r) & (rs < 1.15 * r)
        above = (v >= half) & band
        idx = np.where(above.any(1), band.size - 1 - np.argmax(above[:, ::-1], 1), -1)
        ok = (idx > 0) & (idx < len(rs) - 1)
        i = idx[ok]
        v0, v1 = v[ok, i], v[ok, i + 1]
        f = np.clip((v0 - half[ok, 0]) / np.where(v0 != v1, v0 - v1, 1), 0, 1)
        re = rs[i] + f * (rs[1] - rs[0])
        r, c = _circle_lsq(c[0] + re * np.sin(ang[ok]), c[1] + re * np.cos(ang[ok]))
    return r, c


def session_table(npz, exclude=()):
    from bott import laue
    from bott.experiment import bf_disk_edge, remove_dead_pixels
    d = np.load(npz, allow_pickle=True)
    rows, imgs = [], {}
    for n, img in zip(d["names"], d["pats"]):
        n = str(n)
        if "vac" in n or n[:4] in exclude or "_step" in n:
            continue
        img = remove_dead_pixels(img)[0]
        R, c = bf_disk_edge(img)
        R0, c0 = legacy_edge(img)
        row = {"set": n, "bf_R_px": R, "bf_center_px": list(c), "legacy_R_px": R0, "legacy_center_px": list(c0),
               "legacy_shift_px": float(np.hypot(c0[0] - c[0], c0[1] - c[1]))}
        for m in ("symmetry", "laue"):
            est = []
            for k, dc in enumerate(JITTER):
                ty, tx, info = laue.estimate_tilt(img, (c[0] + dc[0], c[1] + dc[1]), R, 30.0 / R, method=m)
                est.append((ty, tx))
                if k == 0:
                    row[m] = {"tilt_mrad": [ty, tx], "z": info["z"], "edge": info["edge_steps"],
                              "prominence": info["prominence"], "significant": info["significant"]}
            est = np.array(est)
            row[m]["jitter_spread_mrad"] = float(np.hypot(*(est - est[0]).T).max())
        rows.append(row)
        imgs[n] = (img, R, c)
        print(f"{n:6s} R {R:5.2f} (legacy {R0:5.2f}, shift {row['legacy_shift_px']:4.1f} px)  "
              f"sym ({row['symmetry']['tilt_mrad'][0]:6.1f},{row['symmetry']['tilt_mrad'][1]:6.1f}) "
              f"{'SIG' if row['symmetry']['significant'] else '   '}  laue spread {row['laue']['jitter_spread_mrad']:5.1f}",
              flush=True)
    return rows, imgs


def phonon_table(npz, meta_json):
    from bott import laue
    meta = json.load(open(meta_json))["meta"]
    d = np.load(npz)
    out = []
    for k in d.files:
        ty, tx, t = map(float, k.split("_"))
        ey, ex, info = laue.estimate_tilt(d[k], meta["center"], meta["bf_radius_px"], meta["mrad_per_px"],
                                          method="symmetry")
        out.append({"tilt": [ty, tx], "thickness_A": t, "est": [ey, ex], "edge": info["edge_steps"],
                    "prominence": info["prominence"], "significant": info["significant"],
                    "err_plus": float(np.hypot(ey - ty, ex - tx)), "err_minus": float(np.hypot(-ey - ty, -ex - tx))})
    return out


def figures(rows, imgs, ph, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    nc = 8
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.35 * nr))
    t = np.linspace(0, 2 * np.pi, 200)
    for ax in axs.flat:
        ax.axis("off")
    for ax, row in zip(axs.flat, rows):
        img, R, c = imgs[row["set"]]
        ax.imshow(np.log(img + 1e-3 * img.max()), cmap="gray")
        ax.plot(c[1] + R * np.cos(t), c[0] + R * np.sin(t), color="#e8a33d", lw=0.6)
        if row["legacy_shift_px"] > 1:
            r0, c0 = row["legacy_R_px"], row["legacy_center_px"]
            ax.plot(c0[1] + r0 * np.cos(t), c0[0] + r0 * np.sin(t), color="#d1495b", lw=0.6, ls="--")
        s = row["symmetry"]
        mpp = 30.0 / R
        y, x = c[0] + s["tilt_mrad"][0] / mpp, c[1] + s["tilt_mrad"][1] / mpp
        ax.plot(x, y, "o", ms=6, mfc="#2a9df4" if s["significant"] else "none", mec="#2a9df4", mew=1.4)
        ax.set_title(f"{row['set']}  ({s['tilt_mrad'][0]:+.0f}, {s['tilt_mrad'][1]:+.0f})"
                     + ("" if s["significant"] else " ?"), fontsize=8)
        ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    fig.suptitle("Session 2026-09-09: BF edge (orange; dashed red = legacy fit where it moved > 1 px) and 2-fold "
                 "symmetry centre (blue; filled = passes the gate, '?' = not used). Titles: estimate (tilt_y, tilt_x) mrad",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / "session_zone_axis.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    names = [r["set"] for r in rows]
    xs = np.arange(len(rows))
    ax[0].semilogy(xs, [max(r["laue"]["jitter_spread_mrad"], 0.05) for r in rows], "s", color="#d1495b",
                   label="laue (concentric arcs)")
    ax[0].semilogy(xs, [max(r["symmetry"]["jitter_spread_mrad"], 0.05) for r in rows], "o", color="#2a9df4",
                   label="symmetry (2-fold centre)")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(names, rotation=90, fontsize=7)
    ax[0].set_ylabel("max change of estimate under 0.1 px centre jitter [mrad]")
    ax[0].set_title("(a) Experiment: stability of the estimate"); ax[0].legend(fontsize=8)
    mag = np.array([np.hypot(*p["tilt"]) for p in ph])
    inside = np.array([p["edge"] >= 5 for p in ph])
    ep = np.array([p["err_plus"] for p in ph]); em = np.array([p["err_minus"] for p in ph])
    jit = (np.array([p["thickness_A"] for p in ph]) - 310) / 180 * 0.6
    ax[1].plot(mag[inside] + jit[inside], ep[inside], "o", color="#2a9df4", label="c = +tilt, peak inside search")
    ax[1].plot(mag[~inside] + jit[~inside], ep[~inside], "o", mfc="none", color="#2a9df4", label="c = +tilt, peak on boundary")
    ax[1].plot(mag[inside] + jit[inside], em[inside], "x", color="#7a7a7a", label="c = -tilt, peak inside search")
    sig = np.array([p["significant"] for p in ph])
    ax[1].plot(mag[sig] + jit[sig], ep[sig], "*", ms=14, color="#e8a33d", label="passes the gate")
    ax[1].set_xlabel("true tilt magnitude [mrad] (220 A left, 400 A right)")
    ax[1].set_ylabel("estimate error [mrad]")
    ax[1].set_title("(b) Frozen-phonon simulations (8 configs), symmetry"); ax[1].legend(fontsize=7)
    sym_p = [r["symmetry"]["prominence"] for r in rows]
    sym_e = [r["symmetry"]["edge"] for r in rows]
    ax[2].scatter(sym_e, sym_p, c=["#2a9df4" if r["symmetry"]["significant"] else "#d1495b" for r in rows])
    for r, e, p in zip(rows, sym_e, sym_p):
        ax[2].annotate(r["set"], (e, p), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax[2].axhline(1.6, color="#7a7a7a", lw=0.8, ls="--"); ax[2].axvline(5, color="#7a7a7a", lw=0.8, ls="--")
    ax[2].set_xlabel("peak distance from the search boundary [steps]"); ax[2].set_ylabel("prominence over runner-up")
    ax[2].set_title("(c) Experiment: the gate (blue = used, red = fallback)")
    fig.tight_layout()
    fig.savefig(out_dir / "zone_axis_validation.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--phonons", default=str(Path("~/scratch/bott-bench/laue_validation_phonons_patterns.npz").expanduser()))
    ap.add_argument("--out-dir", default=str(REPO / "docs/reports/2026-12-08-bott-round7-report/figures"))
    ap.add_argument("--exclude", nargs="*", default=["1841", "1842", "1844"],
                    help="HHMM of datasets left out (default: the 4 A scans of 2026-09-09, renamed *_step4A)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, imgs = session_table(a.npz, set(a.exclude))
    ph = phonon_table(a.phonons, a.phonons.replace("_patterns.npz", ".json"))
    json.dump({"session": rows, "phonons": ph}, open(out / "zone_axis.json", "w"), indent=1)
    figures(rows, imgs, ph, out)


if __name__ == "__main__":
    main()
