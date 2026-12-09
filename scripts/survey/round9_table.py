"""Round-9 table: for every dataset, where BOTT started (method, value, bounds), what it found, how far apart those
are, and how that compares with round 7 (the lowest-loss pass of the given round-7 results directories).

    python scripts/survey/round9_table.py --results R/session_20260909_r9 \
        --r7 R/session_20260909_r7 R/session_20260909_r7_wide R/session_20260909_r7_thick --json round9_table.json

Unfinished runs are listed with ``finished: false`` and their best-so-far, so the table can be made mid-survey.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session_followup import collect_passes, merge_rows  # noqa: E402


def evals_to_converge(ckpt, tol_mrad=0.25, tol_loss=0.01):
    """First evaluation (1-based) within tol_mrad and tol_loss (relative) of the run's final best; None if never."""
    r = torch.load(ckpt, weights_only=False)
    res, names = r["result"], r["meta"]["names"]
    b = res.best()
    X = res.X.detach().cpu().numpy()
    L = res.pixel_loss.detach().cpu().numpy().reshape(-1)
    iy, ix = names.index("tilt_y_mrad"), names.index("tilt_x_mrad")
    near = (np.hypot(X[:, iy] - b["tilt_y_mrad"], X[:, ix] - b["tilt_x_mrad"]) <= tol_mrad) & \
           (L <= b["pixel_loss"] * (1 + tol_loss))
    return int(np.argmax(near)) + 1 if near.any() else None


def row(ckpt):
    r = torch.load(ckpt, weights_only=False)
    res, meta = r["result"], r["meta"]
    b = res.best()
    cfg = meta["config"]
    ti, th = meta.get("tilt_init") or {}, meta.get("thickness_init") or {}
    names = meta["names"]
    bounds = dict(zip(names, np.asarray(meta["bounds"], float).reshape(len(names), 2).tolist()))
    start = [ti.get("tilt_y_mrad"), ti.get("tilt_x_mrad")]
    out = {
        "name": cfg["name"], "n_eval": len(res.X), "wall_s": float(r.get("wall_s") or 0.0),
        "window_px": meta.get("window_px"),
        "tilt_init": {"mode": ti.get("mode"), "start": start, "estimates": ti.get("estimates"),
                      "agreement_mrad": ti.get("agreement_mrad"),
                      "screen_best": (ti.get("screen") or {}).get("best"),
                      "screen_n_eval": (ti.get("screen") or {}).get("n_evaluations")},
        "bounds": {k: bounds[k] for k in ("tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg") if k in bounds},
        "thickness_init": {"estimates_A": th.get("estimates_A"), "range_A": [th.get("lo_A"), th.get("hi_A")],
                           "ibf": th.get("ibf")},
        "t_range": list(map(float, meta["t_range"])),
        "bott": {"tilt_y_mrad": float(b["tilt_y_mrad"]), "tilt_x_mrad": float(b["tilt_x_mrad"]),
                 "inplane_rotation_deg": float(b.get("inplane_rotation_deg", meta["theta0"])),
                 "thickness_A": float(b["thickness_A"]), "loss": float(b["pixel_loss"])},
    }
    out["n_eval_to_converge"] = evals_to_converge(ckpt)
    out["best_index"] = int(b["index"]) + 1
    bn = Path(ckpt).with_name(Path(ckpt).stem + "_best.npz")
    out["finished"] = bn.exists()
    if bn.exists():
        z = np.load(bn)
        for k in ("thickness_polished_A", "loss_polished", "thickness_window_A", "loss_window", "polish_exact"):
            if k in z.files:
                out["bott"][k] = z[k].item()
    if None not in start:
        out["start_to_result_mrad"] = float(np.hypot(out["bott"]["tilt_y_mrad"] - start[0],
                                                     out["bott"]["tilt_x_mrad"] - start[1]))
    tb = out["bott"].get("thickness_polished_A", out["bott"]["thickness_A"])
    est = th.get("estimates_A") or []
    est = [e for e in est if e is not None and np.isfinite(e)]
    if est:
        out["thickness_result_over_estimate"] = float(tb / np.mean(est))
    lo, hi = out["t_range"]
    out["thickness_at_range_edge"] = bool(min(tb - lo, hi - tb) < 0.02 * (hi - lo))
    out["tilt_at_bound"] = [k for k in ("tilt_y_mrad", "tilt_x_mrad") if k in bounds and
                            min(abs(out["bott"][k] - bounds[k][0]), abs(out["bott"][k] - bounds[k][1]))
                            < 0.02 * (bounds[k][1] - bounds[k][0])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--r7", nargs="*", default=[])
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    rows = [row(f) for f in sorted(Path(a.results).glob("s*/*/*/trial_0.pt"))]
    r7 = {r["name"]: r for r in merge_rows(collect_passes(a.r7, trial=0))} if a.r7 else {}
    for r in rows:
        p = r7.get(r["name"])
        if p:
            r["r7"] = {k: p[k] for k in ("tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg", "thickness_A", "loss",
                                         "n_eval", "pass", "at_bound")}
            r["r7"]["n_eval_to_converge"] = evals_to_converge(p["checkpoint"])
            r["r9_vs_r7_tilt_mrad"] = float(np.hypot(r["bott"]["tilt_y_mrad"] - p["tilt_y_mrad"],
                                                     r["bott"]["tilt_x_mrad"] - p["tilt_x_mrad"]))
            r["r9_vs_r7_thickness_A"] = r["bott"].get("thickness_polished_A", r["bott"]["thickness_A"]) - p["thickness_A"]
    Path(a.json).write_text(json.dumps(rows, indent=1, default=float))
    print(f"{'set':6} {'mode':6} {'start':>15} {'bott':>15} {'d':>5} {'t_est':>6} {'t_bott':>6} {'r7 tilt':>15} "
          f"{'r7 t':>6} {'dr7':>5} {'n':>4} {'conv':>4} {'r7conv':>6} fin")
    for r in rows:
        s, b = r["tilt_init"]["start"], r["bott"]
        t7 = r.get("r7", {})
        f = lambda v: "   ---   " if v is None else f"{v:+6.2f}"  # noqa: E731
        print(f"{r['name']:6} {str(r['tilt_init']['mode']):6} ({f(s[0])},{f(s[1])}) ({b['tilt_y_mrad']:+6.2f},"
              f"{b['tilt_x_mrad']:+6.2f}) {r.get('start_to_result_mrad', np.nan):5.2f} "
              f"{np.mean(r['thickness_init']['estimates_A'] or [np.nan]):6.0f} "
              f"{b.get('thickness_polished_A', b['thickness_A']):6.0f} "
              f"({t7.get('tilt_y_mrad', np.nan):+6.2f},{t7.get('tilt_x_mrad', np.nan):+6.2f}) "
              f"{t7.get('thickness_A', np.nan):6.0f} {r.get('r9_vs_r7_tilt_mrad', np.nan):5.2f} {r['n_eval']:4d} "
              f"{r['n_eval_to_converge'] or -1:4d} {t7.get('n_eval_to_converge') or -1:6d} "
              f"{'y' if r['finished'] else 'n'}")


if __name__ == "__main__":
    main()
