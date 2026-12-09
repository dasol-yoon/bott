"""Round-8 PtyRAD initialisation for targeted reconstructions: depth, defocus, probe window, fixed tilt.

    depth      obj_Nlayer = ceil((1.2 t_BOTT + 50 A) / dz)                                   (user rule, round 8)
    C10        the tcBF/acBF fit (ptyrad_work preparation/acbf.py, fit.json) gives C10 at the mid-plane of the
               object box; PtyRAD's probe enters at the top of the box: C10 = C10_mid - Nlayer dz / 2
               (ptyrad_work handoff --reference-plane entrance). Only C10 is taken from the fit; the other
               coefficients stay as in the template (the fitted C21 / C23 vary by thousands of A between datasets).
    window     simu_Npix = the fit's simu_npix_needed (probe 90 % diameter through the box, in 64 px steps), with
               simu_match_mode resample: a larger real-space window at the same dx.
    tilt       fixed global object tilt (BOTT, or another estimate), as in round 7.

A run spec (JSON list) per reconstruction: label, pattern, tilt [ty, tx], thickness_A, and optionally fit (fit.json),
c10 ('fit' | 'template' | number = mid-plane C10), simu_npix ('fit' | null | int), slice_A, nlayer (overrides
the depth rule), z_recenter_start.

    python scripts/survey/make_ptyrad_r8.py --spec runs.json --template scripts/calibrate/ptyrad_si1758_template.yaml \
        --out-dir ~/scratch/bott-bench/r8/ptyrad --niter 100 --subscan 64
"""
import argparse
import json
import math
from pathlib import Path

import yaml


def n_layers(thickness_A, dz_A):
    return int(math.ceil((1.2 * float(thickness_A) + 50.0) / float(dz_A) - 1e-9))


def c10_entrance(c10_mid, nlayer, dz_A):
    return float(c10_mid) - nlayer * float(dz_A) / 2.0


def make_params(base, run, out_dir, niter=100, subscan=64, scan_step=None):
    p = yaml.safe_load(yaml.safe_dump(base))
    ip = p["init_params"]
    dz = float(run.get("slice_A", 10.0))
    nl = int(run["nlayer"]) if run.get("nlayer") else n_layers(run["thickness_A"], dz)
    ip["obj_Nlayer"], ip["obj_slice_thickness"] = nl, dz
    fit = json.loads(Path(run["fit"]).read_text(encoding="utf-8")) if run.get("fit") else None
    c10 = run.get("c10", "fit")
    ab = dict(ip["probe_aberrations"])
    if c10 == "fit":
        ab["C10"] = round(c10_entrance(fit["aberrations_mid"]["C10"], nl, dz), 2)
    elif c10 != "template":
        ab["C10"] = round(c10_entrance(float(c10), nl, dz), 2)
    ip["probe_aberrations"] = ab
    w = run.get("simu_npix", "fit")
    w = fit["simu_npix_needed"] if w == "fit" else w
    ip["simu_Npix"], ip["simu_match_mode"] = (None, None) if w in (None, 128) else (int(w), "resample")
    ip["meas_params"]["path"] = run["pattern"]
    if scan_step is not None:
        ip["pos_scan_step_size"] = round(float(scan_step), 4)
    ip["tilt_params"] = {"tilt_type": "all", "init_tilts": [[round(float(run["tilt"][0]), 3),
                                                             round(float(run["tilt"][1]), 3)]]}
    p["hypertune_params"]["if_hypertune"] = False
    if "z_recenter_start" in run:
        p["constraint_params"]["obj_z_recenter"]["start_iter"] = run["z_recenter_start"]
    rp = p["recon_params"]
    rp.update({"NITER": niter, "SAVE_ITERS": niter, "output_dir": str(Path(out_dir) / run["label"]),
               "postfix": run["label"]})
    if subscan:
        rp["INDICES_MODE"] = {"mode": "center", "subscan_slow": subscan, "subscan_fast": subscan}
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--subscan", type=int, default=64)
    ap.add_argument("--scan-step", type=float, default=0.5002768623205391)
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.template).read_text(encoding="utf-8"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for run in json.loads(Path(a.spec).read_text(encoding="utf-8")):
        p = make_params(base, run, out, a.niter, a.subscan, a.scan_step)
        f = out / f"params_{run['label']}.yaml"
        f.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True), encoding="utf-8")
        ip = p["init_params"]
        print(f"{run['label']}: {ip['obj_Nlayer']} x {ip['obj_slice_thickness']} A, C10 {ip['probe_aberrations']['C10']}, "
              f"simu_Npix {ip['simu_Npix']}, tilt {ip['tilt_params']['init_tilts'][0]}")
        paths.append(str(f))
    (out / "joblist.txt").write_text("\n".join(paths) + "\n")


if __name__ == "__main__":
    main()
