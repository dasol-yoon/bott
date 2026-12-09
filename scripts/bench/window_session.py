"""Window mode against the exact cupy engine on real session datasets, at their round-7 BOTT optimum.

For one dataset config and each engine variant (exact, window N px), with theta fixed at the BOTT value:

    time      seconds per profile-mode evaluation (cold stack cache, after one warm-up)
    profile   loss at every exit plane at the BOTT tilt: best loss and best thickness
    tilt      1D scans through the BOTT tilt along tilt_y and tilt_x (best-plane loss); the minimum of a parabola
              through the three lowest points, i.e. where each engine would put the optimum

Writes one JSON per dataset. The exact engine is the reference; differences are reported by the summary script.

    python scripts/bench/window_session.py --config configs/altas/session_20260909/1758.yaml \
        --tilt 2.11 4.80 --theta 94.14 --thickness 223 --out window_1758.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def vertex(x, y):
    i = int(np.clip(np.argmin(y), 1, len(y) - 2))
    a, b, c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    return float(-b / (2 * a)) if a > 0 else float(x[np.argmin(y)])


def one(config, window, tilt, theta, t_max, scan_half=2.0, scan_n=9, extra=()):
    import cupy as cp
    from bott.config import load_config
    from bott.pipeline import Problem
    o = [f"simulation.thickness.max_A={t_max}", f"bo.params.thickness_A=[20,{t_max}]", "bo.tilt_init=none",
         f"calibration.inplane_rotation_deg={theta}", "bo.params.inplane_rotation_deg=null",
         "simulation.engine=cupy", f"simulation.window_px={'null' if window is None else window}", *extra]
    pr = Problem(load_config(config, o))
    ty, tx = tilt
    pr.loss_stack(ty, tx)                                                   # warm-up (potential, plans)
    ts = []
    for _ in range(2):
        pr.fm._cache.clear()
        t0 = time.time()
        t, loss = pr.loss_stack(ty, tx, t_stop=t_max)
        cp.cuda.Device().synchronize()
        ts.append(time.time() - t0)
    i = int(np.argmin(loss))
    out = {"window": window, "s_per_eval": float(np.median(ts)), "best_loss": float(loss[i]),
           "best_thickness_A": float(t[i]), "profile_t": t.tolist(), "profile_loss": loss.tolist(),
           "pool_GB": cp.get_default_memory_pool().total_bytes() / 1e9}
    off = np.linspace(-scan_half, scan_half, scan_n)
    for k, name in ((0, "tilt_y"), (1, "tilt_x")):
        ls = []
        for d in off:
            p = [ty, tx]
            p[k] += d
            _, l = pr.loss_stack(*p, t_stop=t_max)
            ls.append(float(np.min(l)))
        out[f"{name}_scan"] = ls
        out[f"{name}_min"] = tilt[k] + vertex(off, np.array(ls))
    out["scan_offsets"] = off.tolist()
    del pr
    cp.get_default_memory_pool().free_all_blocks()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tilt", type=float, nargs=2, required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--thickness", type=float, required=True, help="BOTT thickness; t_max = max(600, 1.3 t)")
    ap.add_argument("--windows", nargs="+", default=["exact", "128", "192", "256", "384"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_max = float(max(600.0, np.ceil(1.3 * a.thickness / 50) * 50))
    res = {"config": a.config, "tilt": a.tilt, "theta": a.theta, "thickness_bott": a.thickness, "t_max": t_max,
           "variants": []}
    for w in a.windows:
        r = one(a.config, None if w == "exact" else int(w), a.tilt, a.theta, t_max)
        res["variants"].append(r)
        print(f"{w:>6}: {r['s_per_eval']:6.2f} s/eval, best {r['best_loss']:.4f} at {r['best_thickness_A']:.0f} A, "
              f"tilt min ({r['tilt_y_min']:+.2f}, {r['tilt_x_min']:+.2f}), pool {r['pool_GB']:.1f} GB", flush=True)
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
