"""BOTT loss along the straight tilt line between two candidate optima (e.g. BOTT against an estimator consensus).

At each tilt on the line from A to B (extended by --extend of the A-B distance on both sides) the loss is minimised
over thickness with the exact full-canvas engine at fixed in-plane rotation; the minimum along the line says which
candidate the data prefer, and how deep the difference is compared with the loss noise between neighbours.

    python scripts/bench/tilt_line_loss.py --config configs/altas/session_20260909/1806.yaml --theta 94.0 \
        --a -5.85 2.95 --b -3.32 2.99 --n 13 --out line_1806.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--a", type=float, nargs=2, required=True, help="tilt A (tilt_y tilt_x) [mrad]")
    ap.add_argument("--b", type=float, nargs=2, required=True, help="tilt B")
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--extend", type=float, default=0.5)
    ap.add_argument("--t-max", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bott.config import load_config
    from bott.pipeline import Problem
    o = [f"simulation.thickness.max_A={a.t_max}", f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none",
         f"calibration.inplane_rotation_deg={a.theta}", "bo.params.inplane_rotation_deg=null"]
    pr = Problem(load_config(a.config, o))
    A, B = np.array(a.a), np.array(a.b)
    s = np.linspace(-a.extend, 1 + a.extend, a.n)
    rows = []
    for si in s:
        ty, tx = A + si * (B - A)
        t0 = time.time()
        t, loss = pr.loss_stack(ty, tx, t_stop=a.t_max)
        i = int(np.argmin(loss))
        rows.append({"s": float(si), "tilt": [float(ty), float(tx)], "loss": float(loss[i]), "thickness_A": float(t[i])})
        print(f"s {si:+.2f}  tilt ({ty:+.2f}, {tx:+.2f})  loss {loss[i]:.5f} at {t[i]:.0f} A  ({time.time() - t0:.1f} s)",
              flush=True)
    Path(a.out).write_text(json.dumps({"config": a.config, "theta": a.theta, "A": a.a, "B": a.b, "rows": rows}))


if __name__ == "__main__":
    main()
