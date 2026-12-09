"""``bott-run``: run BO trials from a YAML config.

    bott-run run   --config configs/si_1758.yaml [--set bo.algo=EI] [--trials 0-4] [--algos EI,EICF]
    bott-run check --config configs/si_1758.yaml          # resolve, validate, print calibration and grid
"""
from __future__ import annotations

import argparse
import logging
import sys

from bott.config import deep_merge, load_config


def _range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bott-run")
    ap.add_argument("command", choices=["run", "check"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--trials", default=None, help="e.g. 0-4 or 0,3 (default: bo.trial)")
    ap.add_argument("--algos", default=None, help="comma-separated (default: bo.algo)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(a.config, a.set)

    from bott.pipeline import Problem, run, run_dir
    pr = Problem(cfg)
    e, s = pr.exp, pr.fm.sim
    print(f"experiment: {e.shape} px, {e.mrad_per_px:.4f} mrad/px, centre {tuple(round(v, 2) for v in e.center_px)}, "
          f"BF radius {e.info['bf_radius_px']:.2f} px")
    if "dose" in e.info:
        d = e.info["dose"]
        print(f"dose: pattern at {d['time']}, vacuum counts interpolated from {d['references_used']} "
              f"-> scale {d['dose_scale']:.4f} relative to the shape vacuum")
    print(f"simulation: gpts {s.gpts()}, max angle {pr.fm.max_angle:.1f} mrad, dz {s.dz:.4f} A, "
          f"t_max {s.t_max} A, blur {pr.fm.det.sigma:.3f} px")
    print(f"BO params {pr.names} bounds {pr.bounds}; theta0 {pr.theta0} deg, theta period {pr.theta_period} deg")
    if s.engine == "cupy":
        print(f"simulator window: {s.window_px() or 'full canvas'}")
    fm = pr.fm
    print(f"detector blur: PSF sigma {fm.sigma_detector:.3f} detector px; applied {fm.det.sigma:.3f} px "
          f"(the window's own k-blur {fm.sigma_window:.3f} px absorbed)" if fm.sigma_window > 0 else
          f"detector blur: PSF sigma {fm.sigma_detector:.3f} detector px")
    if pr.thickness_init is not None:
        th = pr.thickness_init
        print(f"thickness init (I_BF {th['ibf']:.4f}, offset {th['offset']}): estimates "
              f"{[round(v, 1) for v in th['estimates_A']]} A at |tilt| {th['tilt_mags_mrad']} -> "
              f"[{th['lo_A']:.0f}, {th['hi_A']:.0f}] A")
    if pr.tilt_init is not None:
        ti = pr.tilt_init
        if ti["method"] == "bfdf":
            extra = ""
            if "screen" in ti:
                bst = ti["screen"]["best"]
                extra = f", screened {bst['name']} loss {bst['loss']:.3f} ({ti['screen']['n_evaluations']} evaluations)"
            print(f"tilt init (bfdf, {ti['mode']}): ({ti['tilt_y_mrad']:+.2f}, {ti['tilt_x_mrad']:+.2f}) mrad{extra}; "
                  f"BF-DF {ti['agreement_mrad']}; tilt bounds {ti['bounds']}")
        else:
            print(f"tilt init ({ti['method']}): ({ti['tilt_y_mrad']:+.2f}, {ti['tilt_x_mrad']:+.2f}) mrad, z = {ti['z']:.1f}, "
                  f"edge {ti['edge_steps']}, prominence {ti['prominence']:.2f}: "
                  f"{'centre found, used' if ti['used'] else 'no centre, not used'}; tilt bounds {ti['bounds']}")
    if a.command == "check":
        print(f"results would go to {run_dir(cfg)}")
        return 0
    for algo in (a.algos.split(",") if a.algos else [cfg["bo"]["algo"]]):
        for trial in (_range(a.trials) if a.trials else [cfg["bo"]["trial"]]):
            c = deep_merge(cfg, {"bo": {"algo": algo, "trial": trial}})
            _, best, out = run(c, problem=pr)
            print(f"[{algo} trial {trial}] best {best} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
