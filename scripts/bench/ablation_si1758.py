"""One-at-a-time ablation of the Si 1758 preprocessing choices, at fixed tilts (static model).

    python scripts/bench/ablation_si1758.py --out ~/scratch/bott-bench/ablation_si1758.json

For each variant (the production config with one setting reverted) and each tilt, the loss is minimised over the exit
planes (20-400 A), so every number is "best thickness at this tilt". Tilts: the static BO optimum and the MEP values.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bott.config import load_config
from bott.pipeline import Problem

REPO = Path(__file__).resolve().parents[2]
VARIANTS = {
    "production (BF-disk calibration, specimen-disk centre, blur auto)": [],
    "blur none": ["postprocess.detector_blur=none"],
    "centre on the vacuum disk": ["experiment.preprocess.center=vacuum"],
    "PtyRAD calibration (1.0218 mrad/px)": ["calibration.sampling.method=fixed", "calibration.sampling.mrad_per_px=1.0218"],
}
TILTS = {"static BO optimum (2.33, 4.78, 93.97)": (2.327, 4.779, 93.97), "MEP values (-0.1, 2.4, 93.2)": (-0.1, 2.4, 93.2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/si_1758.yaml"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for name, sets in VARIANTS.items():
        pr = Problem(load_config(a.config, sets))
        row = {}
        for tname, (ty, tx, th) in TILTS.items():
            t, loss = pr.loss_stack(ty, tx, th, t_stop=400.0)
            sel = t >= 20.0
            i = int(np.argmin(np.where(sel, loss, np.inf)))
            row[tname] = {"loss": round(float(loss[i]), 4), "thickness_A": round(float(t[i]), 1)}
        row["mrad_per_px"] = round(float(pr.exp.mrad_per_px), 4)
        row["center_px"] = [round(float(c), 2) for c in pr.exp.center_px]
        res[name] = row
        print(name, row, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
