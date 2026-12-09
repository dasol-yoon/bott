"""Tilt-init fallback: screen estimator candidates by the BOTT loss (window engine), against the round-7 BOTT optimum.

For datasets where the BF/DF estimators disagree (the |tilt| >= 15 mrad regime), each candidate tilt (twofold,
twofold_z, bf_dip, df_twofold from session_init_estimators.py) is refined on a small grid (+-half, n x n) with the
loss minimised over thickness, at a fixed in-plane rotation (the session median, as at init time no per-dataset
rotation is known). The candidate whose grid minimum is lowest is the seed; its distance to BOTT says whether the
screen picks the right basin.

    python scripts/bench/candidate_screen.py --estimators init_estimators.json --configs configs/altas/session_20260909 \
        --names s1816 s1817 --theta 93.9 --window 256 --out screen.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
METHODS = ("twofold", "twofold_z", "bf_dip", "df_twofold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimators", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--theta", type=float, default=93.9)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--t-max", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bott.config import load_config
    from bott.pipeline import Problem
    table = {r["name"]: r for r in json.load(open(a.estimators))}
    out = []
    for name in a.names:
        r = table[name]
        o = [f"simulation.thickness.max_A={a.t_max}", f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none",
             f"calibration.inplane_rotation_deg={a.theta}", "bo.params.inplane_rotation_deg=null",
             "simulation.engine=cupy", f"simulation.window_px={a.window}"]
        pr = Problem(load_config(str(Path(a.configs) / f"{name[1:]}.yaml"), o))
        off = np.linspace(-a.half, a.half, a.n)
        res = {"name": name, "bott_tilt": r["bott_tilt"], "tilt_mag": r["tilt_mag"], "candidates": {}}
        t0 = time.time()
        for m in METHODS + ("bott",):
            c = np.array(r["bott_tilt"] if m == "bott" else r[m]["tilt"])
            best = (np.inf, None, None)
            for dy in off:
                for dx in off:
                    t, loss = pr.loss_stack(c[0] + dy, c[1] + dx, t_stop=a.t_max)
                    i = int(np.argmin(loss))
                    if loss[i] < best[0]:
                        best = (float(loss[i]), [float(c[0] + dy), float(c[1] + dx)], float(t[i]))
            res["candidates"][m] = {"start": c.tolist(), "loss": best[0], "tilt": best[1], "thickness_A": best[2],
                                    "err_mrad": float(np.hypot(*(np.array(best[1]) - r["bott_tilt"])))}
        pick = min(METHODS, key=lambda m: res["candidates"][m]["loss"])
        res["pick"] = pick
        res["seconds"] = time.time() - t0
        out.append(res)
        print(f"{name} |tilt| {r['tilt_mag']:5.1f}  pick {pick:10s} err {res['candidates'][pick]['err_mrad']:5.1f}  "
              + "  ".join(f"{m} {v['loss']:.3f}/{v['err_mrad']:.1f}" for m, v in res["candidates"].items())
              + f"  ({res['seconds']:.0f} s)", flush=True)
        Path(a.out).write_text(json.dumps(out))
        del pr


if __name__ == "__main__":
    main()
