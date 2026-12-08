"""Two checks on the Si 1758 problem (static model, fitted blur).

Q9  unit-cell scan vs the legacy 5 x 5 A window scan: best tilt on a local grid around a centre tilt, per mode.
    The plan's threshold: keep the unit-cell default if the best tilt moves by more than 0.5 mrad.
Q2  flip: for a crystal with mirror lines (Si [110], 2mm), the transposed pattern of (t, tau, theta) equals the
    pattern of (t, (tau_x, tau_y), 90 - theta). If so, the handedness cannot be read from the PACBED and must come
    from the raw-data frame (PtyRAD/MEP), as decided.

    python scripts/bench/scan_and_flip_checks.py --centre 2 4 --out ~/scratch/bott-bench/scan_flip.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bott.config import load_config
from bott.pipeline import Problem

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--centre", type=float, nargs=2, default=[2.0, 4.0])
    ap.add_argument("--half", type=float, default=1.5)
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--theta", type=float, default=93.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    # Q2: symmetry of the forward model under transpose
    pr = Problem(load_config(REPO / "configs/si_1758.yaml"))
    t, ty, tx, th = 200.0, a.centre[0], a.centre[1], a.theta
    P = pr.fm.pattern(t, ty, tx, th)
    c = pr.exp.center_px
    Q = pr.fm.pattern(t, tx, ty, 90.0 - th)
    # the detector centre is not on the diagonal, so compare about the optical axis: shift both to a centred grid
    from scipy.ndimage import shift as nd_shift
    Pc = nd_shift(P, (39.5 - c[0], 39.5 - c[1]), order=3)
    Qc = nd_shift(Q, (39.5 - c[0], 39.5 - c[1]), order=3)
    r = np.abs(Pc.T - Qc)[10:-10, 10:-10].sum() / Qc[10:-10, 10:-10].sum()
    r0 = np.abs(Pc.T - nd_shift(pr.fm.pattern(t, ty, tx, 90.0 - th), (39.5 - c[0], 39.5 - c[1]), order=3))[10:-10, 10:-10].sum() / Qc[10:-10, 10:-10].sum()
    res["Q2_transpose_equivalence_relL1"] = float(r)
    res["Q2_control_unswapped_tilt_relL1"] = float(r0)
    print(f"Q2: |P(t,tau,theta).T - P(t,(tx,ty),90-theta)| / sum = {r:.4f}  (control, tilt not swapped: {r0:.4f})",
          flush=True)
    # Q9: local landscapes per scan mode
    g_y = np.linspace(ty - a.half, ty + a.half, a.n)
    g_x = np.linspace(tx - a.half, tx + a.half, a.n)
    for mode, over in {"unit_cells": [], "window_5A": ["simulation.scan.mode=window", "simulation.scan.start_A=[35,35]",
                                                       "simulation.scan.end_A=[40,40]", "simulation.scan.step_A=0.3",
                                                       "simulation.grid=sampling"]}.items():
        prm = Problem(load_config(REPO / "configs/si_1758.yaml", over + ["simulation.thickness.max_A=300",
                                                                         "bo.params.thickness_A=[20,300]"]))
        L = np.zeros((a.n, a.n))
        T = np.zeros((a.n, a.n))
        for i, y in enumerate(g_y):
            for j, x in enumerate(g_x):
                tt, l = prm.loss_stack(y, x, a.theta, t_stop=300)
                L[i, j], T[i, j] = l.min(), tt[np.argmin(l)]
        k = np.unravel_index(np.argmin(L), L.shape)
        res[f"Q9_{mode}"] = {"best_tilt": [float(g_y[k[0]]), float(g_x[k[1]])], "best_t": float(T[k]),
                             "loss": float(L[k]), "grid_y": g_y.tolist(), "grid_x": g_x.tolist(), "L": L.tolist()}
        print(f"Q9 {mode}: best tilt ({g_y[k[0]]:+.2f}, {g_x[k[1]]:+.2f}) t {T[k]:.0f} loss {L[k]:.4g}", flush=True)
    b = [res[f"Q9_{m}"]["best_tilt"] for m in ("unit_cells", "window_5A")]
    res["Q9_tilt_shift_mrad"] = float(np.hypot(b[0][0] - b[1][0], b[0][1] - b[1][1]))
    print("Q9 shift:", res["Q9_tilt_shift_mrad"])
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
