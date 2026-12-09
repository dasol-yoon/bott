"""Compare two thickness branches on the same frozen-phonon configurations (round 9).

Phonon configurations are drawn for a supercell as deep as t_max, so runs to different t_max do not share
displacements: their losses differ by the configuration noise (~0.01-0.03 with 4 configurations), as large as the
thin/thick margins of several thick datasets. Here one simulation to t_max covers both branches; each branch is
scored at its own tilt (from its phonon BO fit); patterns are averaged over --seeds x --configs configurations
(patterns average linearly, so seeds can run one after another within GPU memory).

    python scripts/synthetic/phonon_branch_compare.py --config 1901.yaml --t-max 1900 \
        --thin 10.37 3.11 94.12 --thick 10.2 3.0 94.1 --seeds 1 2 3 4 --configs 4 --out 1901_compare.json

For each branch: the minimum loss inside the branch's thickness range at its tilt, per seed (the noise) and for the
average over all configurations.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--t-max", type=float, default=1900.0)
    ap.add_argument("--thin", type=float, nargs=3, required=True, metavar=("TY", "TX", "THETA"))
    ap.add_argument("--thick", type=float, nargs=3, required=True, metavar=("TY", "TX", "THETA"))
    ap.add_argument("--split", type=float, default=1000.0)
    ap.add_argument("--thin-min", type=float, default=400.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--configs", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.076)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cupy as cp
    import torch
    from bott.config import load_config
    from bott.pipeline import Problem
    sums = {"thin": None, "thick": None}
    per_seed = {"thin": [], "thick": []}
    obj, t = None, None
    for s in a.seeds:
        ovr = ["simulation.engine=cupy", "simulation.window_px=null", f"simulation.thickness.max_A={a.t_max}",
               f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none", "bo.thickness_init=none",
               "specimen.frozen_phonons.enabled=true", f"specimen.frozen_phonons.n_configs={a.configs}",
               f"specimen.frozen_phonons.sigmas={a.sigma}", f"specimen.frozen_phonons.seed={s}"]
        pr = Problem(load_config(a.config, ovr))
        obj = pr.objective
        for br, (ty, tx, th) in (("thin", a.thin), ("thick", a.thick)):
            P, t = pr.fm.stack(ty, tx, th, t_stop=a.t_max)
            sums[br] = P if sums[br] is None else sums[br] + P
            l = obj.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()
            sel = (t >= a.thin_min) & (t < a.split) if br == "thin" else (t >= a.split)
            i = int(np.argmin(np.where(sel, l, np.inf)))
            per_seed[br].append({"seed": s, "loss": float(l[i]), "thickness_A": float(t[i])})
            print(f"seed {s} {br}: {l[i]:.4f} at {t[i]:.0f} A", flush=True)
        del pr
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    out = {"args": vars(a), "per_seed": per_seed}
    for br in ("thin", "thick"):
        P = sums[br] / len(a.seeds)
        l = obj.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()
        sel = (t >= a.thin_min) & (t < a.split) if br == "thin" else (t >= a.split)
        i = int(np.argmin(np.where(sel, l, np.inf)))
        out[br] = {"loss": float(l[i]), "thickness_A": float(t[i]), "curve_thickness_A": t.tolist(), "curve_loss": l.tolist()}
        sd = np.std([r["loss"] for r in per_seed[br]], ddof=1) if len(a.seeds) > 1 else float("nan")
        print(f"{br} ({len(a.seeds) * a.configs} configs): {l[i]:.4f} at {t[i]:.0f} A; per-seed sd {sd:.4f}", flush=True)
    d = out["thick"]["loss"] - out["thin"]["loss"]
    print(f"thick - thin = {d:+.4f} -> {'thin' if d > 0 else 'thick'} branch", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
