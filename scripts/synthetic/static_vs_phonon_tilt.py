"""Is a static-potential fit biased in tilt on frozen-phonon data? (the BOTT forward model has no TDS)

Target: the frozen-phonon PACBED of known tilt (bf_thickness_curves.py output, configuration average, detector frame)
at one thickness. Model: static PACBEDs on a tilt grid around the truth, at every 5th exit plane. Loss per (tilt,
plane): sum of squared differences of the sum-normalised patterns inside the comparison radius (a BOTT-like L2 without
the vacuum calibration); minimised over thickness per tilt, then a parabola through the grid minimum gives the static
best tilt. Its offset from the truth is the tilt bias of a static fit to data with TDS.

    python scripts/synthetic/static_vs_phonon_tilt.py --phonons ph_0-9.npz ph_10-19.npz --tilt-index 1 \
        --thickness 210 --half 3 --n 9 --out static_vs_phonon_A5.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "synthetic"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phonons", nargs="+", required=True)
    ap.add_argument("--tilt-index", type=int, required=True)
    ap.add_argument("--thickness", type=float, nargs="+", default=[210.0])
    ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--radius", type=float, default=45.0)
    ap.add_argument("--absolute", action="store_true",
                    help="compare intensities relative to the incident probe (as BOTT's vacuum calibration), not sum-normalised")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bf_thickness_curves import simulate
    ds = [np.load(f) for f in a.phonons]
    w = np.array([float(d["n_configs"]) for d in ds])
    P = sum(wi * d["patterns"][a.tilt_index].astype(np.float64) for wi, d in zip(w, ds)) / w.sum()
    meta = json.loads(str(ds[0]["meta"]))
    pt = ds[0]["pattern_thickness_A"]
    truth = np.asarray(ds[0]["tilts_det"][a.tilt_index], float)
    t_max = float(max(a.thickness) * 1.5 + 20)
    off = np.linspace(-a.half, a.half, a.n)
    grid = [(float(truth[0] + dy), float(truth[1] + dx)) for dy in off for dx in off]
    t0 = time.time()
    r = simulate(meta.get("cif", str(REPO / "data/si/Si_110.cif")), grid, meta["theta_deg"], [28.0], configs=(None,),
                 t_max=t_max, sampling=meta["sampling_A"], pattern_every=5)
    S, spt = r["patterns"], r["pattern_thickness_A"]                       # (n_tilts, planes, 128, 128)
    print(f"static grid {len(grid)} tilts x {len(spt)} planes in {time.time() - t0:.0f} s", flush=True)
    yy, xx = np.indices(S.shape[-2:])
    m = np.hypot(yy - 64.0, xx - 64.0) * 1.0224 <= a.radius
    # sum-normalised (shape only) or relative to the incident probe of the same tilt (plane 0: absolute, as BOTT)
    Sn = S[..., m] / (S[:, :1, m].sum(-1, keepdims=True) if a.absolute else S[..., m].sum(-1, keepdims=True))
    res = {"absolute": a.absolute, "truth": truth.tolist(), "dir_mag": meta["tilts"][a.tilt_index][:2], "grid_offsets": off.tolist(),
           "targets": []}
    for tA in a.thickness:
        k = int(np.argmin(abs(pt - tA)))
        T = P[k][m] / (P[0][m].sum() if a.absolute else P[k][m].sum())
        L = ((Sn - T) ** 2).sum(-1)                                        # (tilts, planes)
        best_plane = L.argmin(1)
        Lmin = L.min(1).reshape(a.n, a.n)
        i, j = np.unravel_index(np.argmin(Lmin), Lmin.shape)
        def vert(v, c):
            c = int(np.clip(c, 1, len(v) - 2))
            q2, q1, _ = np.polyfit(off[c - 1:c + 2], v[c - 1:c + 2], 2)
            return float(-q1 / (2 * q2)) if q2 > 0 else float(off[c])
        dy, dx = vert(Lmin[:, j], i), vert(Lmin[i, :], j)
        t_fit = float(spt[best_plane.reshape(a.n, a.n)[i, j]])
        res["targets"].append({"thickness_A": float(pt[k]), "bias_mrad": [dy, dx], "bias_mag": float(np.hypot(dy, dx)),
                               "fit_thickness_A": t_fit, "loss_min": float(Lmin.min()),
                               "loss_at_truth": float(Lmin[a.n // 2, a.n // 2]), "loss_map": Lmin.tolist()})
        print(f"truth ({truth[0]:+.2f}, {truth[1]:+.2f}) t {pt[k]:.0f} A: static best tilt offset ({dy:+.2f}, {dx:+.2f}) "
              f"mrad, |{np.hypot(dy, dx):.2f}|, thickness {t_fit:.0f} A; loss min {Lmin.min():.3e} vs at truth "
              f"{Lmin[a.n // 2, a.n // 2]:.3e}", flush=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
