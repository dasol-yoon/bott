"""Summarise BO runs (one directory per algorithm/mode, trial_*.pt inside) against known truth.

    python scripts/analysis/bench_table.py RESULTS_DIR/<name>/<hash> --truth 199.7 1.2 -2.1 35 --floor 0.0535 --out t.json

Per algorithm directory: trials found, evaluations, final best loss, |tilt error| (mrad), |theta error| (deg),
|thickness error| (A), evaluations until the best loss first falls below --floor, median simulation time and median BO
overhead (GP fit + acquisition) per evaluation, from the stored runtimes. Values are median [min, max] over trials.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def summarise(d, truth, floor):
    rows = []
    for f in sorted(Path(d).glob("trial_*.pt")):
        r = torch.load(f, weights_only=False)
        res = r["result"]
        b = res.best()
        th0 = r["meta"].get("theta0")
        th = b.get("inplane_rotation_deg", th0)
        y = np.minimum.accumulate(np.asarray(res.pixel_loss, float).ravel())
        hit = np.flatnonzero(y <= floor)
        rt = res.runtimes or {}
        bo = [g + q for g, q in zip(rt.get("gp", []), rt.get("acqf", []))]
        rows.append({
            "n": len(y), "loss": float(y[-1]),
            "tilt_err": float(np.hypot(b["tilt_y_mrad"] - truth[1], b["tilt_x_mrad"] - truth[2])),
            "theta_err": float(abs((th - truth[3] + 90) % 180 - 90)),
            "t_err": float(abs(b["thickness_A"] - truth[0])),
            "evals_to_floor": int(hit[0] + 1) if len(hit) else None,
            "sim_s": float(np.median(rt["sim"])) if rt.get("sim") else None,
            "bo_s": float(np.median(bo)) if bo else None,
        })
    return rows


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return "—"
    return f"{np.median(v):.3g} [{min(v):.3g}, {max(v):.3g}]" if len(v) > 1 else f"{v[0]:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--truth", type=float, nargs=4, required=True, metavar=("T", "TY", "TX", "THETA"))
    ap.add_argument("--floor", type=float, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = {}
    for d in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        rows = summarise(d, a.truth, a.floor)
        if not rows:
            continue
        out[d.name] = rows
        reached = sum(r["evals_to_floor"] is not None for r in rows)
        print(f"{d.name:14s} trials {len(rows)}  evals {agg([r['n'] for r in rows])}  loss {agg([r['loss'] for r in rows])}"
              f"  tilt_err {agg([r['tilt_err'] for r in rows])}  theta_err {agg([r['theta_err'] for r in rows])}"
              f"  t_err {agg([r['t_err'] for r in rows])}  floor {reached}/{len(rows)} at {agg([r['evals_to_floor'] for r in rows])}"
              f"  sim s {agg([r['sim_s'] for r in rows])}  gp+acqf s {agg([r['bo_s'] for r in rows])}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
