"""Round-10 PtyRAD params: one reconstruction per thin dataset, the same settings for all (user, 2026-12-09).

    object     50 slices of 10 A (50 nm) for every dataset
    tilt       the round-9 BOTT tilt, fixed (r9_table.json from scripts/survey/round9_table.py)
    probe      every fast-acbf aberration (C10, C12, C21, C23; fit.json of ptyrad_work preparation/acbf.py). The fitted
               C10 is at the mid-plane of the object box and PtyRAD v1's probe starts at the top of it:
               C10 = C10_mid - 250 A (PtyRAD v2: probe.init.reference_plane mid)
    window     simu_Npix so that the probe at the bottom slice, with the sideways walk of the tilted propagator, fills at
               most 70 % of it (user, 2026-12-10; scripts/analysis/ptyrad_probe_extent.py), in 64 px steps
    scan       central 64 x 64, batch 16 (256 updates per iteration), 200 iterations; a window too large for a 20 GB
               slice splits the 16 by gradient accumulation
    lr         object 1e-3 (amplitude and phase); probe 1e-4 and positions 5e-4 as in the template

    python scripts/survey/make_ptyrad_r10.py --table r9_table.json --acbf ~/scratch/bott-bench/r10/acbf \
        --template scripts/calibrate/ptyrad_si1758_template.yaml --data-dir DATA --run-dir OUT_ON_CLUSTER \
        --write-dir LOCAL_DIR
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from ptyrad_probe_extent import extent, probe, window_px  # noqa: E402

THIN = ["1744", "1758", "1804", "1806", "1807", "1808", "1810", "1811", "1814", "1816", "1817", "1818", "1819", "1820",
        "1822", "1835", "1837", "1846", "1847", "1848"]
NLAYER, DZ_A = 50, 10.0
NITER, BATCH, SUBSCAN, OBJ_LR = 200, 16, 64, 1e-3
CONV_MRAD = 30.0
MAX_VOXELS = 1.2e8          # batch x layers x px^2 that fits a 2g.20gb slice with 6 probe modes (round 8)


def batch(npix):
    size = BATCH
    while size > 1 and size * NLAYER * npix ** 2 > MAX_VOXELS:
        size //= 2
    return {"size": size, "grad_accumulation": BATCH // size}


def window(ab, tilt, fit):
    """simu_Npix for an entrance probe ab at this tilt, and the extent it is based on."""
    lam, dx = fit["wavelength"], fit["dx_ptyrad"]
    e = extent(probe(ab, CONV_MRAD, lam, dx), dx, lam, (NLAYER - 1) * DZ_A, tilt)
    return window_px(e["centred_A"], dx), e


def make_params(base, run, out_dir):
    p = yaml.safe_load(yaml.safe_dump(base))
    ip, rp, fit = p["init_params"], p["recon_params"], run["fit"]
    ip["obj_Nlayer"], ip["obj_slice_thickness"] = NLAYER, DZ_A
    ab = {k: float(v) for k, v in fit["aberrations_mid"].items()}
    ab["C10"] = round(ab["C10"] - NLAYER * DZ_A / 2, 2)
    ip["probe_aberrations"] = ab
    w, _ = window(ab, run["tilt"], fit)
    ip["simu_Npix"], ip["simu_match_mode"] = (w, "resample") if w > 128 else (None, None)
    ip["meas_params"]["path"] = run["pattern"]
    ip["pos_scan_step_size"] = round(float(fit["meta"]["step"]), 4)
    ip["tilt_params"] = {"tilt_type": "all", "init_tilts": [[round(float(t), 3) for t in run["tilt"]]]}
    for k in ("obja", "objp"):
        p["model_params"]["update_params"][k]["lr"] = OBJ_LR
    p["hypertune_params"]["if_hypertune"] = False
    rp.update({"NITER": NITER, "SAVE_ITERS": 50, "BATCH_SIZE": batch(w),
               "INDICES_MODE": {"mode": "center", "subscan_slow": SUBSCAN, "subscan_fast": SUBSCAN},
               "output_dir": str(Path(out_dir) / run["label"]), "postfix": run["label"]})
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
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.template).read_text(encoding="utf-8"))
    out = Path(a.write_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    runs = make_runs(json.loads(Path(a.table).read_text(encoding="utf-8")), a.acbf, a.data_dir)
    for run in runs:
        p = make_params(base, run, a.run_dir)
        (out / f"params_{run['label']}.yaml").write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True),
                                                          encoding="utf-8")
        ip = p["init_params"]
        print(f"{run['label']}: C10 {ip['probe_aberrations']['C10']:+7.1f}  simu_Npix {ip['simu_Npix']}  "
              f"batch {p['recon_params']['BATCH_SIZE']['size']}  tilt {ip['tilt_params']['init_tilts'][0]}  BOTT t {run['thickness_A']:.0f} A")
    (out / "joblist.txt").write_text("".join(f"{a.run_dir}/params_{r['label']}.yaml\n" for r in runs))
    (out / "runs.json").write_text(json.dumps([{**r, "fit": {k: r["fit"][k] for k in ("aberrations_mid",
                                                                                       "wavelength", "dx_ptyrad")}}
                                               for r in runs], indent=1))


if __name__ == "__main__":
    main()
