"""tcBF defocus (C10) recovery on simulated 4D-STEM of known C10: re-run ptyrad_work preparation/acbf.py and keep
its line-search curve (Sobel focus score vs C10) as JSON, for the simulations in SIM_DIR and the round-8 datasets.

Simulations: scripts/synthetic/sim_4dstem.py (see run_tcbf_c10_series.sh). Run in the fast-acbf env:
    CUDA_VISIBLE_DEVICES=0 python scripts/synthetic/tcbf_c10_curves.py
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/home/cl2696/altas/workspace/ptyrad_work/scripts")
import preparation.acbf as A
out = {}
orig = A.figure
def keep(path_png, stem, meta, fit, tc0, tc1, curve, probes, dx):
    out[stem] = {"c10": curve[:, 0].tolist(), "score": curve[:, 1].tolist(), "line_search": fit["c10_line_search"],
                 "ad_mid": fit["aberrations_mid"]["C10"]}
A.figure = keep
jobs = [(str(f), str(t)) for f, t in
        [(p, p.name.split("_t")[1].split("_")[0]) for p in sorted(Path("/home/cl2696/scratch/bott-bench/r8/acbf_sim").glob("sim_*.hdf5"))]]
real = {"1758": 223, "1806": 211, "1816": 253, "1835": 357, "1857": 998, "1858": 737, "1910": 503}
jobs += [(f"/home/cl2696/scratch/bott-data/raw4d/{n}_300kv_30mrad_300mm_14.5Mx_df10.hdf5", str(round(1.2 * t + 50)))
         for n, t in real.items()]
for f, box in jobs:
    with tempfile.TemporaryDirectory() as d:
        A.main([f, "--out", d, "--box", box, "--device", "cuda"])
json.dump(out, open("/home/cl2696/scratch/bott-bench/r8/acbf_curves/curves.json", "w"))
print("saved", list(out))
