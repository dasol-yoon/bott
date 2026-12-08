"""Loss landscape over (tilt_y, tilt_x) at every exit plane, at a fixed theta: one simulation per tilt.

    python scripts/analysis/landscape.py --config configs/si_1758.yaml --ty -6 6 13 --tx -6 6 13 \
        --out ~/scratch/bott-runs/landscape/si_1758.npz [--shard 0/2] [--theta 93.2] [--set key=value ...]

Shards split the tilt grid row-major; ``--merge`` joins shard files.  Output npz: loss (ny, nx, nt), thickness (nt,),
tilt_y (ny,), tilt_x (nx,), theta, config (yaml text).
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--ty", nargs=3, type=float)
    ap.add_argument("--tx", nargs=3, type=float)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    if a.merge:
        parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(out.with_suffix("")) + ".shard*.npz"))]
        loss = np.full_like(parts[0]["loss"], np.nan)
        for p in parts:
            m = ~np.isnan(p["loss"][..., 0])
            loss[m] = p["loss"][m]
        d = {k: parts[0][k] for k in parts[0].files if k != "loss"}
        np.savez(out, loss=loss, **d)
        print(f"merged {len(parts)} shards -> {out}; missing points: {int(np.isnan(loss[..., 0]).sum())}")
        return
    from bott.config import load_config
    from bott.pipeline import Problem
    cfg = load_config(a.config, a.set)
    pr = Problem(cfg)
    theta = pr.theta0 if a.theta is None else a.theta
    ty = np.linspace(a.ty[0], a.ty[1], int(a.ty[2]))
    tx = np.linspace(a.tx[0], a.tx[1], int(a.tx[2]))
    k, n = (int(v) for v in a.shard.split("/"))
    t_stop = cfg["bo"]["params"]["thickness_A"][1]
    dst = out.with_suffix("") if n == 1 else Path(str(out.with_suffix("")) + f".shard{k}of{n}")
    dst = Path(str(dst) + ".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    loss, thick = None, None
    if dst.exists():                                   # resume: keep finished points
        old = np.load(dst, allow_pickle=True)
        loss, thick = old["loss"], old["thickness"]
    pts = [(i, j) for i in range(len(ty)) for j in range(len(tx))][k::n]

    def save():
        np.savez(dst, loss=loss, thickness=thick, tilt_y=ty, tilt_x=tx, theta=theta, config=yaml.safe_dump(cfg))

    t0 = time.perf_counter()
    for c, (i, j) in enumerate(pts):
        if loss is not None and not np.isnan(loss[i, j, 0]):
            continue
        t, l = pr.loss_stack(ty[i], tx[j], theta, t_stop=t_stop)
        if loss is None:
            loss, thick = np.full((len(ty), len(tx), len(t)), np.nan), t
        loss[i, j] = l
        print(f"[{c + 1}/{len(pts)}] tilt ({ty[i]:+.2f}, {tx[j]:+.2f}) best t {t[np.argmin(l)]:.1f} A "
              f"loss {l.min():.4g}  {time.perf_counter() - t0:.0f}s", flush=True)
        if (c + 1) % 5 == 0:
            save()
    save()
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
