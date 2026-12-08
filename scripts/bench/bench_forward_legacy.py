"""Stage 0 baseline: wall time and peak GPU memory per simulate_cbed call for the three Si runners (old code)."""
import sys, time, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from tests.golden.make_golden import CODE_A, SCAN
from bott.legacy.physics_models import simulate_cbed
import cupy as cp

CFG = {"code_A": dict(CODE_A),
       "code_B": dict(CODE_A, lateral_sampling=0.08, detector_angle=56.1),
       "code_Bph": dict(CODE_A, lateral_sampling=0.08, detector_angle=56.1, use_frozen_phonon=True)}
res = {}
for name, p in CFG.items():
    simulate_cbed(50, 0, 0, p, device_simu="gpu", scan_coords=SCAN)       # warm-up (JIT, FFT plans)
    times = []
    for t in (100, 250, 400):
        cp.get_default_memory_pool().free_all_blocks()
        t0 = time.perf_counter(); simulate_cbed(t, 2, -1, p, device_simu="gpu", scan_coords=SCAN); times.append(time.perf_counter() - t0)
    res[name] = {"t_A": [100, 250, 400], "sec": [round(x, 2) for x in times],
                 "pool_peak_GB": round(cp.get_default_memory_pool().total_bytes() / 1e9, 2)}
    print(name, res[name], flush=True)
Path(sys.argv[1] if len(sys.argv) > 1 else "bench_forward_legacy.json").write_text(json.dumps(res, indent=1))
