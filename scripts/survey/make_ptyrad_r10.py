"""Round-10 PtyRAD params: one reconstruction per thin dataset, the same settings for all (user, 2026-12-09).

    object     50 slices of 10 A (50 nm) for every dataset
    tilt       the round-9 BOTT tilt, fixed (r9_table.json from scripts/survey/round9_table.py)
    probe      every fast-acbf aberration (C10, C12, C21, C23; fit.json of ptyrad_work preparation/acbf.py). The fitted
               C10 is at the mid-plane of the object box and PtyRAD v1's probe starts at the top of it:
               C10 = C10_mid - 250 A (PtyRAD v2: probe.init.reference_plane mid)
    window     simu_Npix 384 for every dataset first (user, 2026-12-10). --rerun writes the second pass: the nine datasets
               whose beam plus sideways walk at the bottom slice takes more than 70 % of it (RERUN; measured by
               scripts/analysis/ptyrad_probe_extent.py), everything else unchanged
    scan       central 64 x 64, batch 16 (256 updates per iteration), 200 iterations
    lr         object 1e-3 (amplitude and phase); probe 1e-4 and positions 5e-4 as in the template

    python scripts/survey/make_ptyrad_r10.py --table r9_table.json --acbf ~/scratch/bott-bench/r10/acbf \
        --template scripts/calibrate/ptyrad_si1758_template.yaml --data-dir DATA --run-dir OUT_ON_CLUSTER \
        --write-dir LOCAL_DIR
"""
import argparse
import json
from pathlib import Path

import yaml

THIN = ["1744", "1758", "1804", "1806", "1807", "1808", "1810", "1811", "1814", "1816", "1817", "1818", "1819", "1820",
        "1822", "1835", "1837", "1846", "1847", "1848"]
NLAYER, DZ_A = 50, 10.0
NITER, BATCH, SUBSCAN, OBJ_LR = 200, 16, 64, 1e-3
NPIX = 384
# second pass
RERUN = {"1816": 512, "1817": 512, "1818": 576, "1819": 512, "1820": 512, "1822": 512, "1846": 512, "1847": 512, "1848": 512}
# refinement of the second pass (user, 2026-12-11), 50 iterations from its checkpoint: 5 A slices where the thickness was
# trusted or noisy; 10 empty slices on top (ptyrad_pad_checkpoint.py) on 1820 and 1822, whose columns reached the top
REFINE = {"1816": {"dz_A": 5.0}, "1817": {"dz_A": 5.0}, "1819": {"dz_A": 5.0}, "1820": {"pad_top": 10}, "1822": {"pad_top": 10}}
REFINE_NITER = 50
REFINE_LR = 0.5            # of every learning rate: at 1x the loss of the converged model rises 3-8 % within 10 iterations
GPU_LOAD = 1.2e8          # batch x slices x px^2 that fits a 2g.20gb slice


def make_params(base, run, out_dir):
    p = yaml.safe_load(yaml.safe_dump(base))
    ip, rp, fit = p["init_params"], p["recon_params"], run["fit"]
    ip["obj_Nlayer"], ip["obj_slice_thickness"] = NLAYER, DZ_A
    ab = {k: float(v) for k, v in fit["aberrations_mid"].items()}
    ab["C10"] = round(ab["C10"] - NLAYER * DZ_A / 2, 2)
    ip["probe_aberrations"] = ab
    npix = run.get("npix", NPIX)
    ip["simu_Npix"], ip["simu_match_mode"] = npix, "resample"
    accum = next(g for g in (1, 2, 4, 8, 16) if BATCH // g * NLAYER * npix ** 2 <= GPU_LOAD)
    ip["meas_params"]["path"] = run["pattern"]
    ip["pos_scan_step_size"] = round(float(fit["meta"]["step"]), 4)
    ip["tilt_params"] = {"tilt_type": "all", "init_tilts": [[round(float(t), 3) for t in run["tilt"]]]}
    for k in ("obja", "objp"):
        p["model_params"]["update_params"][k]["lr"] = OBJ_LR
    p["hypertune_params"]["if_hypertune"] = False
    rp.update({"NITER": NITER, "SAVE_ITERS": 50, "BATCH_SIZE": {"size": BATCH // accum, "grad_accumulation": accum},
               "INDICES_MODE": {"mode": "center", "subscan_slow": SUBSCAN, "subscan_fast": SUBSCAN},
               "output_dir": str(Path(out_dir) / run["label"]), "postfix": run["label"]})
    return p


def make_refine(p, model, dz_A=None, pad_top=0):
    """Continue params p from a checkpoint. dz_A: new slice thickness, with the depth smoothing kept the same in A.
    pad_top: slices already added to the checkpoint."""
    ip, cp, rp = p["init_params"], p["constraint_params"], p["recon_params"]
    for k in ("obj", "probe", "pos"):
        ip[f"{k}_source"], ip[f"{k}_params"] = "PtyRAD", model
    ip["pos_scan_rand_std"] = None                               # or PtyRAD jitters the loaded positions
    cp["obj_z_recenter"]["start_iter"] = None
    rp["NITER"], rp["SAVE_ITERS"] = REFINE_NITER, 25
    ip["obj_Nlayer"] = NLAYER + pad_top
    f = DZ_A / dz_A if dz_A else 1
    if dz_A:
        ip["obj_z_resample"] = {"mode": "target_slice_thickness", "value": dz_A}
        cp["obj_zblur"]["std"] *= f                              # blur and kz filter are in slices
        cp["obj_zblur"]["kernel_size"] = int((cp["obj_zblur"]["kernel_size"] - 1) * f) + 1
        cp["kz_filter"]["beta"] *= f
        p["loss_params"]["loss_sparse"]["weight"] *= f           # a mean over voxels
    for k, v in p["model_params"]["update_params"].items():
        v["lr"] *= REFINE_LR / (f if k in ("obja", "objp") else 1)      # f slices add up to one step of the old slice
    accum = next(g for g in (1, 2, 4, 8, 16) if BATCH // g * ip["obj_Nlayer"] * f * ip["simu_Npix"] ** 2 <= GPU_LOAD)
    rp["BATCH_SIZE"] = {"size": BATCH // accum, "grad_accumulation": accum}
    return p


def make_runs(rows, acbf_dir, data_dir, names=THIN):
    by = {r["name"][1:]: r["bott"] for r in rows}
    runs = []
    for n in names:
        found = sorted(Path(acbf_dir).glob(f"{n}_*/acbf/fit.json"))
        if not found:
            raise FileNotFoundError(f"no fast-acbf fit for {n} in {acbf_dir}")
        b = by[n]
        runs.append({"label": f"s{n}", "pattern": f"{data_dir}/{found[0].parents[1].name}.hdf5",
                     "tilt": [b["tilt_y_mrad"], b["tilt_x_mrad"]],
                     "thickness_A": b.get("thickness_polished_A", b["thickness_A"]),
                     "fit": json.loads(found[0].read_text(encoding="utf-8"))})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="r9_table.json")
    ap.add_argument("--acbf", required=True, help="directory of <stem>/acbf/fit.json")
    ap.add_argument("--template", required=True)
    ap.add_argument("--data-dir", required=True, help="4D-STEM directory as the cluster sees it")
    ap.add_argument("--run-dir", required=True, help="output directory as the cluster sees it")
    ap.add_argument("--write-dir", required=True, help="where to write the params here")
    ap.add_argument("--rerun", action="store_true", help="second pass: the RERUN datasets at their larger window")
    ap.add_argument("--refine", help="JSON {dataset: checkpoint as the cluster sees it}: refine the REFINE datasets")
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.template).read_text(encoding="utf-8"))
    out = Path(a.write_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    runs = make_runs(json.loads(Path(a.table).read_text(encoding="utf-8")), a.acbf, a.data_dir,
                     list(REFINE) if a.refine else list(RERUN) if a.rerun else THIN)
    models = json.loads(Path(a.refine).read_text(encoding="utf-8")) if a.refine else {}
    if a.rerun or a.refine:
        runs = [{**r, "npix": RERUN[r["label"][1:]]} for r in runs]
    for run in runs:
        p = make_params(base, run, a.run_dir)
        if a.refine:
            n = run["label"][1:]
            p = make_refine(p, models[n], **REFINE[n])
        (out / f"params_{run['label']}.yaml").write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True),
                                                          encoding="utf-8")
        ip = p["init_params"]
        print(f"{run['label']}: C10 {ip['probe_aberrations']['C10']:+7.1f}  simu_Npix {ip['simu_Npix']}  "
              f"tilt {ip['tilt_params']['init_tilts'][0]}  BOTT t {run['thickness_A']:.0f} A")
    (out / "joblist.txt").write_text("".join(f"{a.run_dir}/params_{r['label']}.yaml\n" for r in runs))
    (out / "runs.json").write_text(json.dumps([{**r, "fit": {k: r["fit"][k] for k in ("aberrations_mid",
                                                                                       "wavelength", "dx_ptyrad")}}
                                               for r in runs], indent=1))


if __name__ == "__main__":
    main()
