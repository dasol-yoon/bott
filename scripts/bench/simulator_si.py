"""Simulator benchmark on the Si 1758 experimental geometry (80 x 80 crop, 0.997 mrad/px, 300 kV, 30 mrad).

Each variant runs in its own process (clean GPU memory pool) and evaluates the profile-mode forward model at the
Si 1758 optimum: time per evaluation (cold stack cache, after one warm-up), cupy pool peak, and the stack on the
experimental grid. The parent compares every variant with the cupy exact reference at the same t_max: misplaced
electron fraction (1/2 sum |a - b| of unit-sum patterns) at the best plane and at t_max, best thickness, loss, and
the minimum of a tilt_y scan through the optimum.

    python scripts/bench/simulator_si.py --out ~/scratch/bott-bench/simulator_si.json [--quick]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
X = (2.21, 4.73, 94.21)                    # tilt_y, tilt_x (mrad), theta (deg): BOTT optimum on Si 1758
TY = np.round(np.arange(0.5, 4.01, 0.5), 2)


def variants(quick=False):
    v = []
    for tmax in (400, 600):
        v.append(dict(name=f"abtem t{tmax}", engine="abtem", tmax=tmax))
        v.append(dict(name=f"cupy exact t{tmax}", engine="cupy", tmax=tmax, ref=True, scan=True))
        v.append(dict(name=f"cupy exact every2 t{tmax}", engine="cupy", tmax=tmax, every=2, scan=True))
        for w in (256, 384, 512):
            v.append(dict(name=f"cupy window {w} t{tmax}", engine="cupy", tmax=tmax, window=w, scan=True))
        for step in (0.5, 0.75):
            v.append(dict(name=f"cupy exact step {step} t{tmax}", engine="cupy", tmax=tmax, step=step, scan=True))
    if quick:
        v = [x for x in v if x["tmax"] == 400]
    return v


def one(spec, outdir):
    import cupy as cp
    sys.path.insert(0, str(REPO))
    from bott.config import load_config
    from bott.pipeline import Problem
    o = ["bo.thickness_mode=profile", f"simulation.thickness.max_A={spec['tmax']}",
         f"bo.params.thickness_A=[20,{spec['tmax']}]", f"simulation.engine={spec['engine']}"]
    if spec.get("window"):
        o.append(f"simulation.window_px={spec['window']}")
    if spec.get("every"):
        o.append(f"simulation.thickness.every_n_slices={spec['every']}")
    if spec.get("step"):
        o.append(f"simulation.scan.step_A={spec['step']}")
    t0 = time.time()
    pr = Problem(load_config(REPO / "configs/si_1758.yaml", o))
    setup = time.time() - t0
    ts = []
    for _ in range(3):
        pr.fm._cache.clear()
        t0 = time.time()
        img, info = pr.evaluate(list(X))
        cp.cuda.Device().synchronize()
        ts.append(time.time() - t0)
    P, t = pr.fm.stack(*X, t_stop=spec["tmax"])
    prof = info["profile"]
    i = int(np.argmin(prof[1]))
    res = dict(spec, setup_s=round(setup, 1), eval_s=[round(x, 2) for x in ts], eval_s_median=round(float(np.median(ts[1:])), 2),
               pool_GB=round(cp.get_default_memory_pool().total_bytes() / 1e9, 2),
               t_best=float(prof[0][i]), loss_best=float(prof[1][i]),
               n_positions=int(len(pr.fm.sim.fast_engine().positions())) if spec["engine"] == "cupy" else None,
               gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    np.savez_compressed(Path(outdir) / (spec["name"].replace(" ", "_") + ".npz"), P=P.astype(np.float32), t=t)
    if spec.get("scan"):
        sc = []
        for ty in TY:
            _, inf = pr.evaluate([float(ty), X[1], X[2]])
            sc.append(float(inf["profile"][1].min()))
        res["tilt_y_scan"] = sc
        res["tilt_y_min"] = float(TY[int(np.argmin(sc))])
    print("RESULT " + json.dumps(res), flush=True)


def misplaced(a, b):
    return 0.5 * float(np.abs(a / a.sum() - b / b.sum()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/bott-bench/simulator_si.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--only", help="substring of variant names to run")
    a = ap.parse_args()
    outdir = Path(a.out).with_suffix("")
    outdir.mkdir(parents=True, exist_ok=True)
    if a.one:
        return one(json.loads(a.one), outdir)
    rows = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else []
    done = {r["name"] for r in rows}
    for spec in variants(a.quick):
        if spec["name"] in done or (a.only and a.only not in spec["name"]):
            continue
        p = subprocess.run([sys.executable, __file__, "--out", a.out, "--one", json.dumps(spec)], capture_output=True,
                           text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(spec["name"], "FAILED\n", p.stderr[-2000:])
            rows.append(dict(spec, error=p.stderr.strip().splitlines()[-1][:300] if p.stderr.strip() else "no output"))
        else:
            rows.append(json.loads(line[0][7:]))
            r = rows[-1]
            print(f"{r['name']:32s} {r['eval_s_median']:7.2f} s  {r['pool_GB']:6.2f} GB  t* {r['t_best']:6.1f}  "
                  f"loss {r['loss_best']:.5f}  tilt_y min {r.get('tilt_y_min')}", flush=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))
    # accuracy against the cupy exact reference at the same t_max (all on the experimental grid)
    for r in rows:
        if "error" in r:
            continue
        ref = next((q for q in rows if q.get("ref") and q["tmax"] == r["tmax"] and "error" not in q), None)
        if ref is None:
            continue
        A = np.load(outdir / (r["name"].replace(" ", "_") + ".npz"))
        B = np.load(outdir / (ref["name"].replace(" ", "_") + ".npz"))
        for lab, tt in (("t219", 219.0), ("tmax", float(r["tmax"]))):
            ia, ib = int(np.argmin(abs(A["t"] - tt))), int(np.argmin(abs(B["t"] - tt)))
            r[f"misplaced_{lab}"] = misplaced(A["P"][ia], B["P"][ib])
        r["d_loss_rel"] = r["loss_best"] / ref["loss_best"] - 1
        r["d_t_best"] = r["t_best"] - ref["t_best"]
        r["speedup_vs_abtem"] = next((q["eval_s_median"] for q in rows if q["engine"] == "abtem" and q["tmax"] == r["tmax"]
                                      and "error" not in q), np.nan) / r["eval_s_median"]
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"\n{'variant':32s} {'s/eval':>7s} {'x abTEM':>7s} {'GB':>6s} {'t*':>6s} {'dloss':>7s} {'mis219':>7s} {'mis_tmax':>8s} {'ty_min':>6s}")
    for r in rows:
        if "error" in r:
            print(f"{r['name']:32s} ERROR {r['error']}")
            continue
        print(f"{r['name']:32s} {r['eval_s_median']:7.2f} {r.get('speedup_vs_abtem', np.nan):7.1f} {r['pool_GB']:6.2f} "
              f"{r['t_best']:6.1f} {100 * r.get('d_loss_rel', np.nan):6.2f}% {100 * r.get('misplaced_t219', np.nan):6.2f}% "
              f"{100 * r.get('misplaced_tmax', np.nan):7.2f}% {r.get('tilt_y_min', '')}")


if __name__ == "__main__":
    main()
