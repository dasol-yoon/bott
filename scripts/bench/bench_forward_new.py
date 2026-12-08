"""Forward-model cost of the refactored simulator, next to the legacy numbers (bench_forward_legacy.json).

Legacy: one simulate_cbed call = one thickness, potential rebuilt every call (12-16 s for code_A).
New: the potential is built once; one multislice gives every exit plane up to t, so a BO evaluation at thickness t
costs one stack to t (direct mode) or to t_max (profile mode, all thicknesses at once).

    python scripts/bench/bench_forward_new.py ~/scratch/bott-bench/bench_forward_new.json
"""
import json
import sys
import time
from pathlib import Path

import cupy as cp

from bott.config import DEFAULTS, deep_merge
from bott.simulation import Simulator

REPO = Path(__file__).resolve().parents[2]
LEG_SCAN = {"mode": "window", "start_A": [35, 35], "end_A": [40, 40], "step_A": 0.3}


def cfg(**kw):
    c = deep_merge(DEFAULTS, {"specimen": {"cif": str(REPO / "data/si/Si_110.cif")}})
    for k, v in kw.items():
        sec, key = k.split("__", 1)
        c = deep_merge(c, {sec: {key: v}})
    return c


CASES = {
    "code_A-equivalent (77 A, 0.115 A, 40 mrad, dz 3.84, legacy window scan, sampling grid)":
        (cfg(specimen__extent_A=[77.3, 77.3], simulation__lateral_sampling_A=0.115, simulation__grid="sampling",
             simulation__slice_thickness_A=3.84029693, simulation__scan=LEG_SCAN,
             simulation__thickness={"max_A": 400.0, "every_n_slices": 1}), 40.1),
    "new default for code_A geometry (dz 1.92, unit-cell scan, commensurate grid)":
        (cfg(specimen__extent_A=[77.3, 77.3], simulation__lateral_sampling_A=0.115,
             simulation__thickness={"max_A": 400.0, "every_n_slices": 1}), 40.1),
    "Si 1758 production (crop 80: 0.10 A, 58.8 mrad, dz 1.92, unit cell)":
        (cfg(specimen__extent_A=[76.0, 76.0], simulation__lateral_sampling_A=0.10,
             simulation__thickness={"max_A": 400.0, "every_n_slices": 1}), 58.8),
    "Si 1758 production + frozen phonons (8 configs)":
        (cfg(specimen__extent_A=[76.0, 76.0], simulation__lateral_sampling_A=0.10,
             specimen__frozen_phonons={"enabled": True, "n_configs": 8, "sigmas": 0.076, "seed": 42},
             simulation__thickness={"max_A": 400.0, "every_n_slices": 1}), 58.8),
}


def main():
    out = {}
    for name, (c, ma) in CASES.items():
        cp.get_default_memory_pool().free_all_blocks()
        s = Simulator(c, ma)
        t0 = time.perf_counter(); s.potential(); build = time.perf_counter() - t0
        s.stack(0.0, 0.0, 20.0)                                             # warm-up (FFT plans, kernels)
        per_t = {}
        for t in (100.0, 250.0, 400.0):
            t0 = time.perf_counter(); st = s.stack(2.0, -1.0, t); per_t[t] = round(time.perf_counter() - t0, 2)
        out[name] = {"potential_build_s": round(build, 2), "stack_to_t_s": per_t, "n_planes_400": len(st.thickness_A),
                     "gpts": list(s.gpts()) if c["simulation"]["grid"] == "commensurate" else None,
                     "pool_peak_GB": round(cp.get_default_memory_pool().total_bytes() / 1e9, 2)}
        print(name, out[name], flush=True)
        del s
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
