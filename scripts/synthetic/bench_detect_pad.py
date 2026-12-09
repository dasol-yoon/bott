"""Window engines against the full canvas on a real dataset: the detector blur applied to them (round 9).

For each window and blur (sigma "one": the detector PSF fitted on the full canvas; "window": refitted on the window
engine, which also absorbs the window's own k-sampling blur, the BOTT default): seconds per stack at a fixed tilt, and the BOTT loss between the window engine's
pattern stack and the full canvas's, both through the same detector (resample, then the one fitted blur), at every
exit plane up to t_max; reports the loss at the given thickness and the thickness the window would pick when the
full-canvas pattern at that thickness is the target.

    python scripts/synthetic/bench_detect_pad.py --config configs/si_1758.yaml --tilt 0.59 4.0 --theta 93.9 \
        --thickness 219 --t-max 280 --windows 128 192 256 384 512 --json out.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tilt", type=float, nargs=2, required=True)
    ap.add_argument("--theta", type=float, default=93.9)
    ap.add_argument("--thickness", type=float, required=True)
    ap.add_argument("--t-max", type=float, required=True)
    ap.add_argument("--windows", type=int, nargs="+", default=[128, 192, 256, 384, 512])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--with-pad", action="store_true", help="also zero-padded detection (needs 53cd8aa; reverted)")
    ap.add_argument("--tilt-fit", action="store_true", help="also fit the tilt (9x9, +-1 mrad) against the full canvas")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    import cupy as cp
    from bott.config import load_config
    from bott.pipeline import Problem
    base = ["simulation.engine=cupy", "postprocess.detector_blur=auto", f"simulation.thickness.max_A={a.t_max}",
            f"bo.params.thickness_A=[20,{a.t_max}]", "bo.tilt_init=none", "bo.thickness_init=none"]

    def run(window, pad, sigma="one"):
        extra = [] if pad == "1" else [f"simulation.window_detect_pad={pad}"]   # padding: reverted, see 0d31488
        cfg = load_config(a.config, base + [f"simulation.window_px={window}"] + extra)
        pr = Problem(cfg)
        fm = pr.fm
        if sigma == "one":                                              # the full-canvas fit on every engine
            fm.det.sigma = fm.sigma_exact
            fm._cache.clear()
        ty, tx = a.tilt
        fm.stack(ty, tx, a.theta)                                       # warm-up (transmissions, probe)
        ts = []
        for _ in range(a.repeats):
            fm._cache.clear()
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            P, t = fm.stack(ty, tx, a.theta)
            cp.cuda.Device().synchronize()
            ts.append(time.perf_counter() - t0)
        eng = fm.sim.fast_engine()
        return P, t, float(np.median(ts)), {"pad": int(getattr(eng, "pad", 1)), "dk_mrad": list(eng.angular_sampling),
                                            "sigma_px": float(fm.det.sigma)}, pr

    Pe, te, se, ie, pr = run("null", 1)
    import torch
    from bott.bo import Objective
    b = pr.cfg["bo"]
    k = int(np.argmin(abs(te - a.thickness)))
    obj = Objective(Pe[k], b["reduction"], b["loss"], b["tile_scale"])
    rows = [{"window": None, "pad": 1, "s_per_stack": se, **ie, "loss_at_t": 0.0, "t_pick": float(te[k])}]
    print(f"full canvas: {se:.2f} s, sigma {ie['sigma_px']:.3f}", flush=True)
    def tilt_fit(fm, half=1.0, n=9):
        """Best (d tilt_y, d tilt_x, thickness) on a grid about the true tilt, thickness profiled."""
        ty, tx = a.tilt
        best = (np.inf, None)
        for dy in np.linspace(-half, half, n):
            for dx in np.linspace(-half, half, n):
                P, t = fm.stack(ty + dy, tx + dx, a.theta)
                l = obj.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()
                i = int(np.argmin(l))
                if l[i] < best[0]:
                    best = (float(l[i]), (float(dy), float(dx), float(t[i])))
        return best

    for w in a.windows:
        for pad, sg in (("1", "one"), ("1", "window"), ("auto", "one")):
            if pad == "auto" and not a.with_pad:
                continue
            P, t, s, info, prw = run(w, pad, sg)
            l = obj.pixel_loss(torch.as_tensor(P)).squeeze(-1).numpy()
            j = int(np.argmin(abs(t - a.thickness)))
            i = int(np.argmin(l))
            r = {"window": w, "pad_spec": pad, "sigma_mode": sg, "s_per_stack": s, **info, "loss_at_t": float(l[j]),
                 "t_pick": float(t[i]), "loss_at_pick": float(l[i])}
            if a.tilt_fit:
                lf, (dy, dx, tf) = tilt_fit(prw.fm)
                r.update(fit_loss=lf, fit_dtilt_mrad=[dy, dx], fit_thickness_A=tf)
            rows.append(r)
            print(f"window {w} pad {pad} (p={info['pad']}) sigma {sg} {info['sigma_px']:.3f}: {s:.2f} s, loss at t "
                  f"{r['loss_at_t']:.4f}, picks {r['t_pick']:.0f} A (loss {r['loss_at_pick']:.4f})"
                  + (f", tilt fit d=({dy:+.2f},{dx:+.2f}) t={tf:.0f} loss {lf:.4f}" if a.tilt_fit else ""), flush=True)
    Path(a.json).write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
