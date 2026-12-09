"""Follow-up of a session survey (scripts/survey/make_session_configs.py).

    # PtyRAD v1 params with the object tilt fixed at each data set's BOTT estimate
    python scripts/survey/session_followup.py ptyrad --results RESULTS/session_20260909 \
        --template scripts/calibrate/ptyrad_si1758_template.yaml --out-dir PTYRAD_DIR --niter 100

    # table + figure: BOTT estimates (and PtyRAD checks, if --ptyrad-dir has reconstructions) against acquisition time
    python scripts/survey/session_followup.py summary --results RESULTS/session_20260909 [--ptyrad-dir PTYRAD_DIR] \
        --out summary.png --json summary.json

RESULTS/<session>/s<HHMM>/<hash>/<algo>_profile/trial_0.pt are the BO checkpoints (name s<HHMM> from the config).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def collect(results, trial=1):
    rows = []
    for f in sorted(Path(results).glob(f"s*/*/*/trial_{trial}.pt")):
        r = torch.load(f, weights_only=False)
        res, meta = r["result"], r["meta"]
        b = res.best()
        cfg = meta["config"]
        bounds = dict(zip(meta["names"], np.asarray(meta["bounds"], float).reshape(len(meta["names"]), 2).tolist()))
        at_bound = [k for k in ("tilt_y_mrad", "tilt_x_mrad", "inplane_rotation_deg") if k in bounds
                    and min(abs(float(b[k]) - bounds[k][0]), abs(float(b[k]) - bounds[k][1])) < 0.02 * (bounds[k][1] - bounds[k][0])]
        info = meta.get("exp_info", {})
        rows.append({
            "name": cfg["name"], "time": cfg["name"][1:3] + ":" + cfg["name"][3:5],
            "pattern": cfg["experiment"]["pattern"]["path"], "n_eval": len(res.X),
            "thickness_A": float(b["thickness_A"]), "tilt_y_mrad": float(b["tilt_y_mrad"]),
            "tilt_x_mrad": float(b["tilt_x_mrad"]),
            "inplane_rotation_deg": float(b.get("inplane_rotation_deg", meta["theta0"])),
            "loss": float(b["pixel_loss"]), "t_max_A": float(meta["t_range"][1]),
            "dose_scale": float(info.get("dose", {}).get("dose_scale", 1.0)),
            "at_bound": at_bound, "trial": trial, "checkpoint": str(f),
            # a run still going has a checkpoint but no best-pattern file yet (when it saves patterns)
            "finished": (f.parent / f"trial_{trial}_best.npz").exists() or not cfg["output"].get("save_patterns"),
        })
    return rows


def collect_passes(results, trial=1):
    """collect() over several results directories; each row's ``pass`` is its directory name. Unfinished runs are
    skipped, so a partial pass never wins the merge."""
    rows = []
    for d in results:
        for r in collect(d, trial):
            if not r.get("finished", True):
                print(f"skipped (still running): {Path(d).name}/{r['name']}")
                continue
            r["pass"] = Path(d).name
            rows.append(r)
    return rows


def merge_rows(rows):
    """One row per set: the pass with the lowest loss (the same data and loss, so losses compare across passes,
    whatever their bounds), sorted by set name. ``other_passes`` keeps what the others found."""
    best = {}
    for r in rows:
        if r["name"] not in best or r["loss"] < best[r["name"]]["loss"]:
            best[r["name"]] = r
    out = []
    for name in sorted(best):
        b = dict(best[name])
        b["other_passes"] = [{"pass": r["pass"], "loss": r["loss"], "at_bound": r["at_bound"]}
                             for r in rows if r["name"] == name and r is not best[name]]
        out.append(b)
    return out


def n_layers(t_A, slice_A=10.0, margin=1.2, lo=30, hi=72):
    """PtyRAD slices to cover ``margin`` x the BOTT thickness (vacuum either side absorbs the rest), within [lo, hi].
    Too thin an object compresses the residual slice lean, which is the tilt readout."""
    return int(min(max(int(-(-margin * t_A // slice_A)), lo), hi))


def scan_step_A(path):
    """Real-space scan step of a 4D file, in A (the session mixes 0.5 A and 4 A scans under the same file name)."""
    import h5py
    with h5py.File(path, "r") as f:
        c = f["datacube_root/metadatabundle/calibration"]
        unit = c["R_pixel_units"][()]
        unit = unit.decode() if isinstance(unit, bytes) else str(unit)
        step = float(c["R_pixel_size"][()])
    return step * {"A": 1.0, "nm": 10.0}[unit]


def cmd_ptyrad(a):
    base = yaml.safe_load(Path(a.template).read_text(encoding="utf-8"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in collect(a.results, a.trial):
        if a.only and r["name"] not in a.only:
            continue
        step = scan_step_A(r["pattern"])
        if step > a.max_step_A:                                   # too little probe overlap for ptychography
            print(f"{r['name']}: scan step {step:.2f} A > {a.max_step_A} A, skipped")
            continue
        p = yaml.safe_load(yaml.safe_dump(base))
        p["init_params"]["meas_params"]["path"] = r["pattern"]
        p["init_params"]["pos_scan_step_size"] = round(step, 4)
        p["init_params"]["tilt_params"] = {"tilt_type": "all",
                                           "init_tilts": [[round(r["tilt_y_mrad"], 3), round(r["tilt_x_mrad"], 3)]]}
        p["hypertune_params"]["if_hypertune"] = False
        if a.layers_auto:
            dz = float(p["init_params"]["obj_slice_thickness"])
            p["init_params"]["obj_Nlayer"] = n_layers(r["thickness_A"], dz, 1.2, a.layers_min, a.layers_max)
        p["recon_params"].update({"NITER": a.niter, "SAVE_ITERS": a.niter, "output_dir": str(out / r["name"]),
                                  "postfix": "tilt_bott"})
        f = out / f"params_{r['name']}.yaml"
        f.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True), encoding="utf-8")
        paths.append(str(f))
    (out / "joblist.txt").write_text("\n".join(paths) + "\n")
    print(f"{len(paths)} PtyRAD params -> {out}")


def ptyrad_results(d):
    sys.path.insert(0, str(Path(__file__).parents[1] / "calibrate"))
    sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
    from mep_reference import analyse
    from plot_ptyrad_check import final_loss
    out = {}
    for sub in sorted(Path(d).glob("s*")):
        models = sorted(sub.rglob("model_iter*.hdf5"))
        if not models:
            continue
        res, _ = analyse(models[-1])
        it, loss = final_loss(sub)
        out[sub.name] = {"iter": it, "loss_single": loss, "lean_y_mrad": res["tilt_y_mrad"],
                         "lean_x_mrad": res["tilt_x_mrad"], "theta_004_deg": res["inplane_rotation_deg"],
                         "thickness_fwhm_A": res["thickness_fwhm_A"]}
    return out


def cmd_summary(a):
    sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
    from _style import SERIES, TEXT2, plt, setup
    rows = merge_rows(collect_passes(a.results, a.trial))
    pty = {}
    for d in (a.ptyrad_dir or []):
        pty.update(ptyrad_results(d))
    for r in rows:
        r["ptyrad"] = pty.get(r["name"])
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    hdr = f"{'set':6s} {'t (A)':>7s} {'tilt_y':>7s} {'tilt_x':>7s} {'theta':>7s} {'loss':>7s} {'dose':>6s} {'evals':>5s}"
    hdr += "   PtyRAD: theta  FWHM  lean (y, x)" if pty else ""
    print(hdr)
    for r in rows:
        s = (f"{r['name']:6s} {r['thickness_A']:7.1f} {r['tilt_y_mrad']:+7.2f} {r['tilt_x_mrad']:+7.2f} "
             f"{r['inplane_rotation_deg']:7.2f} {r['loss']:7.3f} {r['dose_scale']:6.3f} {r['n_eval']:5d}")
        if r["thickness_A"] > r["t_max_A"] - 5:
            s += "  t AT UPPER BOUND"
        if r["at_bound"]:
            s += "  AT BOUND: " + ",".join(r["at_bound"])
        if r["other_passes"]:
            s += f"  [{r['pass']}; " + ", ".join(f"{o['pass']} {o['loss']:.3f}" for o in r["other_passes"]) + "]"
        p = r["ptyrad"]
        if p:
            s += (f"   {p['theta_004_deg']:6.2f} {p['thickness_fwhm_A']:5.0f}  "
                  f"({p['lean_y_mrad']:+.2f}, {p['lean_x_mrad']:+.2f})")
        print(s)
    if not a.out:
        return
    setup()
    tm = np.array([int(r["time"][:2]) * 60 + int(r["time"][3:]) for r in rows]) / 60.0
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True, sharex=True)
    ax[0, 0].plot(tm, [r["thickness_A"] for r in rows], "o", color=SERIES[0], ms=7, label="BOTT")
    if pty:
        ax[0, 0].plot(tm, [r["ptyrad"]["thickness_fwhm_A"] if r["ptyrad"] else np.nan for r in rows], "s",
                      mfc="none", color=SERIES[1], ms=8, mew=1.5, label="PtyRAD FWHM")
        ax[0, 0].legend(frameon=False, fontsize=8)
    ax[0, 0].set_ylabel("thickness (Å)")
    ax[0, 1].plot(tm, [r["tilt_y_mrad"] for r in rows], "o", color=SERIES[0], ms=7, label="tilt_y")
    ax[0, 1].plot(tm, [r["tilt_x_mrad"] for r in rows], "s", color=SERIES[1], ms=7, label="tilt_x")
    ax[0, 1].axhline(0, color=TEXT2, lw=0.8)
    lim = max(20.0, 1.1 * max(abs(r[k]) for r in rows for k in ("tilt_y_mrad", "tilt_x_mrad")))
    for lo, hi in ((17.5, lim), (-lim, -17.5)):                 # beyond ~1 deg the tilted propagator is approximate
        ax[0, 1].axhspan(lo, hi, color=TEXT2, alpha=0.08, lw=0)
    ax[0, 1].set_ylim(-lim, lim)
    ax[0, 1].set_ylabel("BOTT tilt (mrad)")
    ax[0, 1].legend(frameon=False, fontsize=8)
    ax[1, 0].plot(tm, [r["inplane_rotation_deg"] for r in rows], "o", color=SERIES[0], ms=7, label="BOTT")
    if pty:
        ax[1, 0].plot(tm, [r["ptyrad"]["theta_004_deg"] if r["ptyrad"] else np.nan for r in rows], "s",
                      mfc="none", color=SERIES[1], ms=8, mew=1.5, label="PtyRAD 004")
        ax[1, 0].legend(frameon=False, fontsize=8)
    ax[1, 0].set_ylabel("in-plane rotation θ (°)")
    th = np.array([r["inplane_rotation_deg"] for r in rows])
    lo, hi = np.median(th) - 4, np.median(th) + 4                  # an off-scale PtyRAD readout must not flatten θ
    ax[1, 0].set_ylim(lo, hi)
    off = [(t, r) for t, r in zip(tm, rows) if r["ptyrad"] and not lo <= r["ptyrad"]["theta_004_deg"] <= hi]
    if off:                                                       # one marker each on the floor, values in one note
        ax[1, 0].plot([t for t, _ in off], [lo + 0.12] * len(off), "v", color=SERIES[1], ms=6)
        txt = (", ".join(f"{r['name'][1:]} {r['ptyrad']['theta_004_deg']:.0f}°" for _, r in off) if len(off) <= 6
               else f"{len(off)} sets")
        ax[1, 0].text(0.01, 0.06, f"▼ PtyRAD 004 off scale (readout failed): {txt}",
                      transform=ax[1, 0].transAxes, fontsize=7.5, color=TEXT2)
    ax[1, 1].plot(tm, [r["loss"] for r in rows], "o", color=SERIES[0], ms=7, label="BOTT loss")
    ax[1, 1].set_ylabel("best loss")
    for x in ax[1]:
        x.set_xlabel("acquisition time (h)")
    fig.suptitle(a.title, fontsize=10)
    fig.savefig(a.out, dpi=130)
    print("->", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ptyrad")
    p.add_argument("--results", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--niter", type=int, default=100)
    p.add_argument("--trial", type=int, default=1)
    p.add_argument("--only", nargs="*", help="set names to write (e.g. s1835 s1837); default all")
    p.add_argument("--layers-auto", action="store_true", help="obj_Nlayer from 1.2 x the BOTT thickness")
    p.add_argument("--layers-min", type=int, default=30)
    p.add_argument("--layers-max", type=int, default=72)
    p.add_argument("--max-step-A", type=float, default=1.0,
                   help="skip sets scanned more coarsely than this (A); the step itself is read from each file")
    s = sub.add_parser("summary")
    s.add_argument("--results", required=True, nargs="+", help="one or more passes; the lowest loss per set wins")
    s.add_argument("--ptyrad-dir", nargs="*")
    s.add_argument("--out")
    s.add_argument("--json")
    s.add_argument("--trial", type=int, default=1)
    s.add_argument("--title", default="Session survey: BOTT estimates against acquisition time")
    a = ap.parse_args()
    {"ptyrad": cmd_ptyrad, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
