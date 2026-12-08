"""1-D loss scan along tilt_y at fixed tilt_x and theta, best exit plane per point, for several configs.

    python scripts/analysis/tilt_y_scan.py --config configs/si_1758.yaml configs/si_1758_phonons.yaml \
        --labels static phonons --tx 4.78 --theta 94.0 --ty -2 -1 0 1 2 3 4 --out scan.json

Answers: where along tilt_y does each forward model put its minimum, and how deep is it? (The PACBED BO on Si 1758
lands at tilt_y ~ +2.4 with the static model, while PtyRAD's residual slice lean is zero near tilt_y ~ 0.)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bott.config import load_config
from bott.pipeline import Problem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--tx", type=float, required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--ty", type=float, nargs="+", required=True)
    ap.add_argument("--tmax", type=float, default=400.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"tx": a.tx, "theta": a.theta, "ty": a.ty}
    for cfg, lab in zip(a.config, a.labels):
        pr = Problem(load_config(cfg))
        rows = []
        for ty in a.ty:
            t, loss = pr.loss_stack(ty, a.tx, a.theta, t_stop=a.tmax)
            sel = t >= 20.0
            i = int(np.argmin(np.where(sel, loss, np.inf)))
            rows.append({"ty": ty, "loss": float(loss[i]), "thickness_A": float(t[i])})
            print(f"{lab:10s} ty {ty:+5.2f}  loss {loss[i]:.4f}  t {t[i]:.0f}", flush=True)
            Path(a.out).write_text(json.dumps({**res, lab: rows}, indent=1))
        res[lab] = rows
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
