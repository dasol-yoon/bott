"""PtyRAD v1 params that differ from a template only in the (fixed) global object tilt, for the downstream check:
does the tilt BOTT estimates from the PACBED give a better ptychographic reconstruction than the alternatives?

    python scripts/calibrate/make_ptyrad_fixed_tilt.py --template scripts/calibrate/ptyrad_si1758_template.yaml \
        --meas /home/fs01/cl2696/workspace/+data/20260909_CHL_Andromeda_AWS_JJ02/fix/1758_300kv_30mrad_300mm_14.5Mx_df10.hdf5 \
        --out-dir /home/fs01/cl2696/bott-runs/ptyrad_si1758 --niter 100 \
        --tilt zero 0 0 --tilt mep -0.1 2.4 --tilt bott TY TX

Writes <out-dir>/params_<name>.yaml and <out-dir>/joblist.txt (one params path per line, for ptyrad_array.sub).
"""
import argparse
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--meas", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--tilt", nargs=3, action="append", required=True, metavar=("NAME", "TY", "TX"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path(a.template).read_text(encoding="utf-8"))
    paths = []
    for name, ty, tx in a.tilt:
        p = yaml.safe_load(yaml.safe_dump(base))
        p["init_params"]["meas_params"]["path"] = a.meas
        p["init_params"]["tilt_params"] = {"tilt_type": "all", "init_tilts": [[float(ty), float(tx)]]}
        p["hypertune_params"]["if_hypertune"] = False
        p["recon_params"].update({"NITER": a.niter, "SAVE_ITERS": a.niter, "output_dir": str(out / name),
                                  "postfix": f"tilt_{name}"})
        f = out / f"params_{name}.yaml"
        f.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True), encoding="utf-8")
        paths.append(str(f))
    (out / "joblist.txt").write_text("\n".join(paths) + "\n")
    print("\n".join(paths))


if __name__ == "__main__":
    main()
