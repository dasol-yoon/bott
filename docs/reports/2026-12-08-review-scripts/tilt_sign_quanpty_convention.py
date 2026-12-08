"""Which way does PACBED contrast move for a quanpty/PtyRAD object tilt? (evidence for PLAN.md Stage 4)

Convention under test (quanpty `_ptyrad_tilt_to_abtem` + `abtem_path` transpose):
  object tilt (tilt_y, tilt_x) -> abTEM beam tilt (-tilt_x, -tilt_y); abTEM (kx, ky) output -> (ky, kx).
Measure: cross-correlate the high-passed tilted PACBED with the untilted one inside the BF disk.
Result 2026-12-08 (RTX 5000 Ada, abTEM 1.0.12): +3 mrad tilt_y -> +2.8 mrad along +row,
+3 mrad tilt_x -> +2.8 mrad along +col; negative tilts mirror it (0.25 mrad/px quantisation).
Run: conda activate bott; python tilt_sign_quanpty_convention.py <path/to/one_layer_Si_110_77A.cif>
"""
import sys
import numpy as np, abtem, ase.io
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

abtem.config.set({"device": "gpu"})
atoms = ase.io.read(sys.argv[1])
cell = np.diag(atoms.cell)
atoms = atoms * (int(np.ceil(25 / cell[0])), int(np.ceil(25 / cell[1])), int(np.ceil(200 / cell[2])))
pot = abtem.Potential(atoms, sampling=0.1, slice_thickness=cell[2] / 2)

def pacbed(ty, tx):
    probe = abtem.Probe(energy=300e3, semiangle_cutoff=30, tilt=(-tx, -ty))
    probe.grid.match(pot)
    c = np.array(atoms.cell.diagonal()[:2]) / 2
    scan = abtem.GridScan(start=c - 2.5, end=c + 2.5, sampling=0.5)
    m = probe.scan(pot, scan=scan, detectors=abtem.PixelatedDetector(max_angle=60))
    a = m.compute(progress_bar=False).array.mean((0, 1))
    a = a.get() if hasattr(a, "get") else np.asarray(a)
    return a.T  # (ky, kx)

P0 = pacbed(0, 0); n = P0.shape[0]; c0 = n // 2
lam = 12.2643 / np.sqrt(300e3 * (1 + 0.978476e-6 * 300e3)); mrad_px = lam / pot.extent[0] * 1e3
yy, xx = np.mgrid[:n, :n]; mask = ((yy - c0) ** 2 + (xx - c0) ** 2) < (20 / mrad_px) ** 2
hp = lambda P: (P - gaussian_filter(P, 4)) * mask
Q0 = hp(P0)
for ty, tx in [(3, 0), (0, 3), (-3, 0), (0, -3)]:
    C = fftconvolve(hp(pacbed(ty, tx)), Q0[::-1, ::-1], mode="full")
    pk = np.array(np.unravel_index(np.argmax(C), C.shape), float)
    print(f"object tilt ty={ty:+} tx={tx:+} mrad -> contrast shift (row, col) mrad = {((pk - (n - 1)) * mrad_px).round(2)}")
