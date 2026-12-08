"""BOTT 4D-STEM simulation (individual CBEDs) of a turned and tilted crystal, plus a PtyRAD v1 params file, to check
BOTT's convention with an independent inverse method: PtyRAD reconstructs the object, and the tilt (slice-to-slice
shift) and the lattice orientation of the reconstruction must reproduce the inputs.

    conda activate bott
    python scripts/synthetic/make_bott_4d.py --out ~/scratch/bott-data/synthetic/bott4d_q1 \
        --theta 35 --tilt 1.2 -2.1 --thickness 200
    conda activate ptyrad-v1 && ptyrad run --params_path <out>/ptyrad_params.yaml --gpuid 0

Scan: 64 x 64 positions at 0.5 A (PtyRAD raster: slow = rows = y, fast = cols = x). Patterns: 128 x 128 at
dk = 0.0519 1/A (the Si 1758 PtyRAD calibration), optical axis at pixel 64 (fftshift convention), float32.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from bott.config import DEFAULTS, deep_merge
from bott.detector import Detector
from bott.simulation import Simulator, wavelength_A

REPO = Path(__file__).resolve().parents[2]
PTYRAD_TEMPLATE = Path("~/scratch/bott-data/mep/AWS_JJ_02_Si.yaml").expanduser()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--theta", type=float, default=35.0)
    ap.add_argument("--tilt", type=float, nargs=2, default=[1.2, -2.1])
    ap.add_argument("--thickness", type=float, default=200.0)
    ap.add_argument("--extent", type=float, default=52.0)
    ap.add_argument("--sampling", type=float, default=0.065)
    ap.add_argument("--scan", type=int, default=64)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--npix", type=int, default=128)
    ap.add_argument("--dk", type=float, default=0.0519)
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    import abtem
    lam = wavelength_A(300e3)
    mpp = a.dk * lam * 1e3
    corner = (a.npix / 2) * np.sqrt(2) * mpp + 2 * mpp
    cfg = deep_merge(DEFAULTS, {"specimen": {"cif": a.cif, "extent_A": [a.extent, a.extent]},
                                "simulation": {"lateral_sampling_A": a.sampling, "thickness": {"max_A": a.thickness}}})
    sim = Simulator(cfg, corner, rotate_atoms_deg=a.theta)
    box = np.array(sim.atoms().cell.lengths()[:2])
    span = a.scan * a.step
    start = box / 2 - span / 2
    det = Detector((a.npix, a.npix), mpp, (a.npix // 2, a.npix // 2), oversample=4)
    t0 = time.perf_counter()
    meas = np.zeros((a.scan, a.scan, a.npix, a.npix), np.float32)        # (y, x, ky, kx)
    rows_per = max(1, a.chunk // a.scan)
    for y0 in range(0, a.scan, rows_per):
        ny = min(rows_per, a.scan - y0)
        # abTEM scan axes are (x, y): one block of ny rows (y) by all columns (x)
        scan = abtem.GridScan(start=(start[0], start[1] + y0 * a.step),
                              end=(start[0] + span, start[1] + (y0 + ny) * a.step), gpts=(a.scan, ny), endpoint=False)
        dp, samp = sim.cbeds_4d(*a.tilt, a.thickness, scan)               # (x, y, ky, kx)
        blk = det.resample(dp.reshape(-1, *dp.shape[-2:]), samp, 0.0)
        blk = blk.get() if hasattr(blk, "get") else np.asarray(blk)
        meas[y0:y0 + ny] = blk.reshape(a.scan, ny, a.npix, a.npix).transpose(1, 0, 2, 3)
        print(f"rows {y0 + ny}/{a.scan}  {time.perf_counter() - t0:.0f}s", flush=True)
    import h5py
    with h5py.File(out / "bott_4d.hdf5", "w") as f:
        f.create_dataset("dp", data=meas.reshape(-1, a.npix, a.npix), chunks=(64, a.npix, a.npix))
    np.save(out / "pacbed.npy", meas.mean((0, 1)))
    n_slices = int(round(a.thickness / 10.0))
    truth = {"tilt_y_mrad": a.tilt[0], "tilt_x_mrad": a.tilt[1], "inplane_rotation_deg": a.theta,
             "thickness_A": float(sim.n_slices_for(a.thickness) * sim.dz), "scan": [a.scan, a.scan, a.step],
             "scan_start_A_xy": start.tolist(), "dk": a.dk, "mrad_per_px": mpp, "npix": a.npix,
             "sim_sampling_A": a.sampling, "extent_A": box.tolist(), "wall_s": time.perf_counter() - t0,
             "layout": "dp[(iy * N + ix)] = CBED at (y0 + iy*step, x0 + ix*step); (ky, kx); centre at npix // 2"}
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    # PtyRAD v1 params from the Si 1758 template (MEP reconstruction), adapted to the simulation
    p = yaml.safe_load(PTYRAD_TEMPLATE.read_text(encoding="utf-8"))
    ip = p["init_params"]
    ip.update({"probe_aberrations": {"C10": 0.0}, "meas_Npix": a.npix, "pos_N_scans": a.scan ** 2,
               "pos_N_scan_slow": a.scan, "pos_N_scan_fast": a.scan, "pos_scan_step_size": a.step,
               "meas_calibration": {"mode": "dk", "value": a.dk}, "probe_pmode_max": 1, "obj_Nlayer": n_slices,
               "obj_slice_thickness": 10, "meas_reshape": [-1, a.npix, a.npix], "pos_scan_rand_std": 0.0,
               "meas_params": {"path": str(out / "bott_4d.hdf5"), "key": "dp"},
               "tilt_params": {"tilt_type": "all", "init_tilts": [[0, 0]]}})
    p["model_params"]["detector_blur_std"] = None
    p["model_params"]["update_params"]["probe_pos_shifts"] = {"start_iter": None, "lr": 0, "end_iter": None}
    p["recon_params"].update({"NITER": 200, "output_dir": str(out / "ptyrad"), "SAVE_ITERS": 50})
    p["hypertune_params"]["if_hypertune"] = False
    (out / "ptyrad_params.yaml").write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main()
