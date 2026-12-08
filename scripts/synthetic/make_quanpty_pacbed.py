"""Synthetic PACBED with known (thickness, tilt, theta), simulated by quanpty (an independent multislice driver).

The crystal is turned by theta (BOTT sense: counter-clockwise as displayed) by rotating the atoms, tilted by the
detector-frame object tilt through quanpty's PtyRAD-convention probe tilt, scanned over a window (no unit-cell
periodicity is assumed) and averaged.  Every exit plane is kept, so one run gives a thickness series.  Patterns are
resampled onto a detector that mimics the Si 1758 data set (80 x 80 px, 0.9974 mrad/px, off-centre optical axis).

    conda activate bott
    python scripts/synthetic/make_quanpty_pacbed.py --out ~/scratch/bott-data/synthetic/si110_q1 \
        --theta 35 --tilt 1.2 -2.1 --t-max 260

Writes pacbed_stack.npy (n_planes, 80, 80), thickness_A.npy, vacuum.npy, truth.json, and pacbed_<t>A.npy for the
planes listed with --export.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from bott.conventions import abtem_to_yx
from bott.detector import Detector
from bott.simulation import layer_spacing, read_cell, rotate_atoms_in_box

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--theta", type=float, default=35.0)
    ap.add_argument("--tilt", type=float, nargs=2, default=[1.2, -2.1], help="detector-frame object tilt y x, mrad")
    ap.add_argument("--t-max", type=float, default=260.0)
    ap.add_argument("--extent", type=float, default=60.0)
    ap.add_argument("--sampling", type=float, default=0.1)
    ap.add_argument("--scan", type=int, default=32, help="N x N window scan")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=2, help="exit plane every n slices")
    ap.add_argument("--det", type=float, nargs=4, default=[80, 0.9974, 39.71, 39.47],
                    metavar=("SIZE", "MRAD_PER_PX", "ROW0", "COL0"))
    ap.add_argument("--export", type=float, nargs="*", default=[120.0, 200.0])
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    from quanpty.simulation.simulator import Simulator as QSim
    cell = read_cell(a.cif)
    dz = layer_spacing(cell)
    lx, ly, lz = cell.cell.lengths()
    reps = (int(np.ceil(a.extent / lx)), int(np.ceil(a.extent / ly)), int(np.ceil(a.t_max / lz)))
    atoms = rotate_atoms_in_box(cell, reps, a.theta)
    params = {
        "cell_params": {"mode": "from_cif", "path": a.cif, "cell_extent": [a.extent, a.extent, a.t_max]},
        "potential_params": {"lateral_sampling": a.sampling, "vertical_sampling": dz, "parametrization": "lobato",
                             "projection": "finite", "use_frozen_phonon": False, "exit_planes": a.every},
        "probe_params": {"kv": 300, "convergence_angle": 30.0, "defocus": 0.0, "aberrations": None,
                         "tilt": [float(v) for v in a.tilt]},
        "scan_params": {"N_fast": a.scan, "N_slow": a.scan, "step_size": a.step, "affine": None, "jitter_std": 0.0},
        "detector_params": {"collection_angle": "cutoff", "output_cbed_shape": None},
        "output_params": {"output_dir": str(out / "quanpty_run"), "prefix_time": None, "chunk_size": 64},
    }
    q = QSim(params, device="gpu", verbose=False)
    q.atoms = atoms                                   # rotated crystal instead of the as-read CIF
    t0 = time.perf_counter()
    q._ensure_initialized()
    n = len(q.pos_ang_xy)
    acc = None
    for s in range(0, n, 64):
        r = q.run(start_idx=s, end_idx=min(n, s + 64), save=False)      # (n_exit, N, ky, kx), quanpty (ky, kx)
        part = np.asarray(r, np.float64).sum(1)
        acc = part if acc is None else acc + part
        print(f"positions {min(n, s + 64)}/{n}  {time.perf_counter() - t0:.0f}s", flush=True)
    stack = acc / n
    thick = np.asarray(q.abtem_potential.exit_thicknesses, float)
    if len(thick) == stack.shape[0] - 1:
        thick = np.concatenate([[0.0], thick])
    samp = tuple(q.abtem_probe.angular_sampling[::-1])                   # (dky, dkx)
    vac = q.abtem_probe.build().diffraction_patterns(max_angle="cutoff").compute(progress_bar=False).array
    vac = abtem_to_yx(vac.get() if hasattr(vac, "get") else np.asarray(vac))
    size, mpp, r0, c0 = a.det
    det = Detector((int(size), int(size)), mpp, (r0, c0), oversample=8)
    P = np.asarray(det.resample(stack, samp, 0.0))
    V = np.asarray(det.resample(vac[None], samp, 0.0))[0]                # its own grid; both centred at n // 2
    if thick[0] == 0.0:
        print(f"check: entrance plane vs vacuum, relative L1 = {np.abs(P[0] - V).sum() / V.sum():.2e}")
    np.save(out / "pacbed_stack.npy", P.astype(np.float32))
    np.save(out / "thickness_A.npy", thick)
    np.save(out / "vacuum.npy", V.astype(np.float32))
    exported = {}
    for t in a.export:
        i = int(np.argmin(np.abs(thick - t)))
        f = out / f"pacbed_{thick[i]:.1f}A.npy"
        np.save(f, P[i].astype(np.float32))
        exported[f.name] = float(thick[i])
    truth = {"tilt_y_mrad": a.tilt[0], "tilt_x_mrad": a.tilt[1], "inplane_rotation_deg": a.theta,
             "exported": exported, "convention": "BOTT/PtyRAD detector-frame object tilt; theta CCW as displayed",
             "simulator": "quanpty Simulator (abTEM path), static potential, window scan",
             "extent_A": a.extent, "sampling_A": a.sampling, "slice_A": dz, "scan": [a.scan, a.scan, a.step],
             "detector": {"shape": [int(size)] * 2, "mrad_per_px": mpp, "center_px": [r0, c0]},
             "sim_sampling_mrad": list(samp), "sim_shape": list(stack.shape[1:]), "wall_s": time.perf_counter() - t0}
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main()
