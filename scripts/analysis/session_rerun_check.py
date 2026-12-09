"""Which datasets of a session need a BOTT refit or a PtyRAD re-run: depth sums of the PtyRAD reconstructions with
the decision on each, and a JSON table (tilt init, BOTT result, PtyRAD readouts, decision) for the report.

Criteria
  PtyRAD re-run  (a) the thickness FWHM is not contained: the per-slice phase contrast is still above half its
                     maximum within MARGIN_SLICES of the top or bottom of the object (the depth wrapped);
                 (b) the columns are not straight: |residual lean| > LEAN_MAX_MRAD on either axis.
  BOTT refit     (c) a BOTT parameter ended at its search bound;
                 (d) the PtyRAD thickness is contained but differs from BOTT by more than THICK_TOL (ratio outside
                     [1/(1+THICK_TOL), 1+THICK_TOL]).
(a)-(b) are the user's rule (2026-12-08); (c)-(d) are ours.

The tilt init of the winning BO pass is read from the work-pool task logs (bott-run prints "tilt init (...)"); a pass
run with tilt_init none has no such line and its bounds come from its config.

    python scripts/analysis/session_rerun_check.py --merged summary/session_r7_merged.json \
        --ptyrad-dir P/session_r7_b1 P/session_r7_b2d P/session_r7_b3w P/session_r7_b4 \
        --logs session_20260909_r7=LOCKS/session_r7_fb970eb session_20260909_r7_wide=LOCKS/session_r7_wide \
               session_20260909_r7_thick=LOCKS/session_r7_extra \
        --out rerun_check.png --json rerun_check.json
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibrate"))

MARGIN_SLICES = 2
LEAN_MAX_MRAD = 1.0
THICK_TOL = 0.25
T_PLANE_A = 10.0      # profile mode keeps every 2nd exit plane (~5 A slices): within one plane of t_max = at the bound
INIT = re.compile(r"^tilt init \((\w+)\): \(([-+\d.]+), ([-+\d.]+)\) mrad, z = ([\d.]+), edge (\d+), prominence ([\d.]+): "
                  r"(centre found, used|no centre, not used); tilt bounds (\[\[.*\]\])")
BO_BOUNDS = re.compile(r"BO params \[.*?\] bounds (\[\(.*?\)\])")


def tilt_inits(logs):
    """{(pass, dataset): {...}} from work-pool lock dirs (each <lock>/<i>/task.log)."""
    out = {}
    for spec in logs:
        pas, lock = spec.split("=", 1)
        for log in sorted(Path(lock).glob("*/task.log")):
            txt = log.read_text(errors="replace")
            m = re.search(r"s(\d{4})", txt)
            if not m:
                continue
            name = "s" + m.group(1)
            rec = {"source": "none (pass without tilt init)", "estimate_mrad": None, "used": False}
            b = BO_BOUNDS.search(txt)
            if b:
                rec = {"source": "none (hand-set bounds)", "estimate_mrad": None, "used": False,
                       "bounds": [list(x) for x in ast.literal_eval(b.group(1))[:2]]}
            for line in txt.splitlines():
                g = INIT.match(line.strip())
                if g:
                    used = g.group(7).startswith("centre found")
                    rec = {"source": g.group(1) + (" seed" if used else " rejected, fallback"),
                           "estimate_mrad": [float(g.group(2)), float(g.group(3))], "used": used,
                           "z": float(g.group(4)), "edge": int(g.group(5)), "prominence": float(g.group(6)),
                           "bounds": ast.literal_eval(g.group(8))[:2]}
            out[(pas, name)] = rec
    return out


def depth_profile(model, margin=10):
    import h5py
    with h5py.File(model, "r") as ck:
        dz = float(np.asarray(ck["optimizable_tensors"]["slice_thickness"][()]).ravel()[0])
        dx = float(ck["model_attributes"]["dx"][()])
        objp = np.asarray(ck["optimizable_tensors"]["objp"]).sum(0)
        npix = ck["optimizable_tensors"]["probe"].shape[-1]
        pos = np.asarray(ck["model_attributes"]["crop_pos"]) + npix // 2
    crop = objp[:, pos[:, 0].min() + margin:pos[:, 0].max() - margin, pos[:, 1].min() + margin:pos[:, 1].max() - margin]
    std = crop.reshape(len(crop), -1).std(1)
    idx = np.flatnonzero(std >= 0.5 * std.max())
    touches = ([] if idx[0] >= MARGIN_SLICES else ["top"]) + ([] if idx[-1] <= len(std) - 1 - MARGIN_SLICES else ["bottom"])
    return crop.sum(0), dx, dz, len(std), touches, [int(idx[0]), int(idx[-1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--ptyrad-dir", nargs="+", required=True)
    ap.add_argument("--logs", nargs="+", required=True, help="pass=lockdir, pass = the results dir name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--width-A", type=float, default=30.0)
    a = ap.parse_args()
    from _style import plt, setup
    from mep_reference import analyse
    from ptyrad_session_sections import latest_models
    merged = json.load(open(a.merged))
    inits = tilt_inits(a.logs)
    models = latest_models(a.ptyrad_dir)
    rows = []
    for r in merged:
        n, f = r["name"], models.get(r["name"])
        pas = Path(r["pass"]).name
        row = {"name": n, "time": r["time"], "pass": pas, "tilt_init": inits.get((pas, n)),
               "bott": {"thickness_A": r["thickness_A"], "tilt_mrad": [r["tilt_y_mrad"], r["tilt_x_mrad"]],
                        "theta_deg": r["inplane_rotation_deg"], "loss": r["loss"], "at_bound": r["at_bound"]}}
        if f is not None:
            res, _ = analyse(f)
            zs, dx, dz, nz, touches, span = depth_profile(f)
            contained = not touches
            lean = [res["tilt_y_mrad"], res["tilt_x_mrad"]]
            row["ptyrad"] = {"model": str(f), "fwhm_A": res["thickness_fwhm_A"], "depth_A": nz * dz, "contained": contained,
                             "fwhm_slices": span, "n_slices": nz, "touches": touches,
                             "lean_mrad": lean, "theta_004_deg": res["inplane_rotation_deg"],
                             "d_measured_A": res["d004_measured_A"]}
            why_p = ([] if contained else [f"FWHM reaches the {' and '.join(touches)}"]) + \
                    ([f"lean {max(lean, key=abs):+.1f} mrad"] if max(abs(v) for v in lean) > LEAN_MAX_MRAD else [])
            ratio = res["thickness_fwhm_A"] / r["thickness_A"]
            bound = list(r["at_bound"]) + (["thickness"] if r["thickness_A"] >= r["t_max_A"] - T_PLANE_A else [])
            why_b = ([f"{', '.join(bound)} at bound"] if bound else []) + \
                    ([f"PtyRAD/BOTT thickness {ratio:.2f}"] if contained and abs(np.log(ratio)) > np.log(1 + THICK_TOL) else [])
            row["decision"] = {"ptyrad_rerun": why_p, "bott_refit": why_b}
            row["_zs"], row["_dx"] = zs, dx
        rows.append(row)
        print(n, pas, row["tilt_init"] and row["tilt_init"]["source"], row.get("decision"), flush=True)

    setup()
    nc = 6
    nr = int(np.ceil(len(rows) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.3 * nc, 2.8 * nr + 0.5))
    for ax in axs.flat:
        ax.set_axis_off()
    for ax, row in zip(axs.flat, rows):
        if "_zs" not in row:
            continue
        zs, dx = row["_zs"], row["_dx"]
        h = min(int(a.width_A / dx), *zs.shape) // 2
        cy, cx = zs.shape[0] // 2, zs.shape[1] // 2
        sub = zs[cy - h:cy + h, cx - h:cx + h]
        ax.imshow(sub, cmap="gray", extent=[0, sub.shape[1] * dx, sub.shape[0] * dx, 0])
        ax.set_axis_on(); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        d, p = row["decision"], row["ptyrad"]
        ok = not d["ptyrad_rerun"] and not d["bott_refit"]
        col = "#2d6a2d" if ok else ("#b5361d" if d["bott_refit"] else "#9a6200")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=col, lw=4, clip_on=False))
        b = row["bott"]
        ax.set_title(f"{row['name'][1:]}   BOTT {b['thickness_A']:.0f} Å\nPtyRAD FWHM {p['fwhm_A']:.0f} / depth {p['depth_A']:.0f} Å",
                     fontsize=7.5, loc="left")
        short = lambda w: w.replace("FWHM reaches the ", "FWHM at ").replace(" and ", " + ")
        tags = (["OK"] if ok else []) + [f"PtyRAD: {short(w)}" for w in d["ptyrad_rerun"]] + \
               [f"BOTT: {w}" for w in d["bott_refit"]]
        ax.text(0.03, 0.03, "\n".join(tags), transform=ax.transAxes, fontsize=6.5, color="white", va="bottom",
                bbox={"facecolor": col, "alpha": 0.85, "pad": 2, "lw": 0})
    fig.suptitle(f"PtyRAD depth sums at the BOTT tilt ({a.width_A:.0f} Å field).  Green: OK.  "
                 f"Amber: PtyRAD re-run (FWHM within {MARGIN_SLICES} slices of the object top/bottom, or |lean| > {LEAN_MAX_MRAD:g} mrad).\n"
                 f"Red: BOTT refit (parameter at a bound, or contained PtyRAD thickness off BOTT by > {THICK_TOL:.0%}).",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()), h_pad=1.8, w_pad=0.6)
    fig.savefig(a.out, dpi=110)
    for row in rows:
        row.pop("_zs", None); row.pop("_dx", None)
    json.dump(rows, open(a.json, "w"), indent=1, default=float)
    n_p = sum(bool(r.get("decision", {}).get("ptyrad_rerun")) for r in rows)
    n_b = sum(bool(r.get("decision", {}).get("bott_refit")) for r in rows)
    print(f"{len(rows)} datasets: PtyRAD re-run {n_p}, BOTT refit {n_b} -> {a.out}")


if __name__ == "__main__":
    main()
