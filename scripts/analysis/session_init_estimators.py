"""Tilt-initialisation estimators on every dataset of a session, against the round-7 BOTT tilts.

For each dataset (the pass with the lowest loss) the experiment is reloaded through its own resolved config, so the
crop, centre, mrad/px and vacuum are those of the fit. Estimators (tilt_y, tilt_x in mrad, detector frame):

    twofold   bott.laue.estimate_tilt(method='symmetry') on the full pattern (round-7 auto init)
    bf_dip    bott.zone_axis.bf_dip: absorption minimum of pattern / vacuum inside the BF disk
    df_*      dark-field estimators (bott.zone_axis), for zone axes outside the disk

Writes a JSON table (estimate, its score / gate inputs, error against BOTT) and prints a summary.

    python scripts/analysis/session_init_estimators.py --results R/session_20260909_r7 R/..._wide R/..._thick \
        --json init_estimators.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "survey"))


def load(run, trial):
    from bott.config import load_config
    from bott.experiment import load_experiment
    cfg = load_config(run / f"trial_{trial}.config.yaml", check=False)
    return load_experiment(cfg)


def estimates(e, methods):
    from bott import laue, zone_axis
    R = 30.0 / e.mrad_per_px
    out = {}
    if "twofold" in methods:
        ty, tx, info = laue.estimate_tilt(e.full_pattern, e.full_center_px, R, e.mrad_per_px, method="symmetry")
        out["twofold"] = {"tilt": [ty, tx], "gate": info["significant"], "z": info["z"],
                          "prominence": info["prominence"], "edge": info["edge_steps"]}
    for m, kw in (("twofold_z", {"norm": "z", "min_overlap": 0.1, "search_mrad": 50.0}),):
        if m in methods:
            ty, tx, info = laue.estimate_tilt(e.full_pattern, e.full_center_px, R, e.mrad_per_px, method="symmetry", **kw)
            out[m] = {"tilt": [ty, tx], "z": info["z"], "prominence": info["prominence"], "edge": info["edge_steps"]}
    if "bf_dip" in methods:
        pos, info = zone_axis.bf_dip(e.pattern, e.vacuum, e.center_px, R)
        t = laue.SIGN * pos * e.mrad_per_px
        out["bf_dip"] = {"tilt": [float(t[0]), float(t[1])], "z": info["z"], "depth": info["depth"],
                         "edge_px": info["edge_px"]}
    for m in methods:
        if m.startswith("df_"):
            fn = getattr(zone_axis, m)
            pos, info = fn(e.full_pattern, e.full_center_px, R)
            t = laue.SIGN * np.asarray(pos) * e.mrad_per_px
            out[m] = {"tilt": [float(t[0]), float(t[1])], **{k: v for k, v in info.items() if np.isscalar(v)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["twofold", "bf_dip"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    from session_followup import collect_passes, merge_rows
    rows = merge_rows(collect_passes(a.results, a.trial))
    table = []
    for r in rows:
        if a.only and r["name"] not in a.only:
            continue
        e = load(Path(r["checkpoint"]).parent, a.trial)
        b = np.array([r["tilt_y_mrad"], r["tilt_x_mrad"]])
        est = estimates(e, a.methods)
        for m, v in est.items():
            v["err_mrad"] = float(np.hypot(*(np.asarray(v["tilt"]) - b)))
        table.append({"name": r["name"], "bott_tilt": b.tolist(), "tilt_mag": float(np.hypot(*b)),
                      "thickness_A": r["thickness_A"], "mrad_per_px": e.mrad_per_px, **est})
        print(f"{r['name']} |tilt| {np.hypot(*b):5.1f} t {r['thickness_A']:5.0f}  "
              + "  ".join(f"{m} {v['err_mrad']:5.1f}" + (" G" if v.get("gate") else "")
                          + (f" z{v['z']:.1f}" if "z" in v else "") for m, v in est.items()), flush=True)
    json.dump(table, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
