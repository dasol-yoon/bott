"""Numerical checks of the BOTT PACBED input/simulation pipeline (code_A / code_B runners).
Run from the repo root with the `bott` env active."""
import json, os, sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, '.')
from bott.legacy.io import load_tif
from bott.legacy.utils import measure_bf_disk_radius, get_EM_constants
from bott.legacy.physics_models import simulate_cbed, resample_to_angular_grid

out = {}

# ---------- 1. experimental data geometry ----------
pairs = {'A': ('data/A_1758_PACBED_rotated_cropped_corner57mrad.tif', 'data/A_1750_vac_PACBED_rotated_cropped_corner57mrad.tif', 30.0, 40.1),
         'B': ('data/B_1758_PACBED_rotated_cropped.tif', 'data/B_1750_vac_PACBED_rotated_cropped.tif', 30.0, 56.1)}
for k, (gt_p, vac_p, alpha, det) in pairs.items():
    gt, vac = load_tif(gt_p).astype(float), load_tif(vac_p).astype(float)
    r = measure_bf_disk_radius(vac)
    s = alpha / r
    # disk centre from the thresholded mask (centroid) vs. the (M-1)/2 assumed by resample_to_angular_grid
    m = vac > 0.5 * vac.max()
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (np.argmax(sizes) + 1)
    cy, cx = ndimage.center_of_mass(m)
    # radius sensitivity to the threshold choice
    rr = {th: measure_bf_disk_radius(vac, th) for th in (0.3, 0.4, 0.5, 0.6, 0.7)}
    # hot-pixel robustness: one pixel at 3x max
    vh = vac.copy(); vh[2, 2] = 3 * vac.max()
    r_hot = measure_bf_disk_radius(vh)
    M = gt.shape
    out[k] = dict(shape=M, dtype=str(load_tif(gt_p).dtype), gt_sum=gt.sum(), vac_sum=vac.sum(), beam_fraction=gt.sum() / vac.sum(),
                  gt_min=gt.min(), vac_min=vac.min(),
                  disk_radius_px=r, mrad_per_px=s, half_width_mrad=(M[0] / 2) * s, corner_mrad=(M[0] / 2) * s * np.sqrt(2),
                  det_angle=det, disk_center_yx=(cy, cx), assumed_center=((M[0] - 1) / 2, (M[1] - 1) / 2),
                  radius_vs_threshold=rr, radius_with_hot_pixel=r_hot)
    print(k, json.dumps(out[k], indent=1, default=float))

# ---------- 2. abTEM axis convention / sampling ----------
import abtem, ase
print('abtem', abtem.__version__)
base = dict(path_crystal='data/one_layer_Si_110_77A.cif', potential_extent_x=77.3, potential_extent_y=77.3,
            lateral_sampling=0.115, vertical_sampling=3.8, potential_parametrization='lobato', potential_projection='finite',
            random_seed=42, use_frozen_phonon=False, num_phonon_configs=1, phonon_sigma={'Si': 0.1},
            energy=300e3, convergence_angle=30.0, df=0, aberrations={}, detector_angle=40.1, scan_step_size=0.3, return_pacbed=True)
cell = ase.io.read(base['path_crystal'])
out['cif_cell'] = np.diag(cell.cell).tolist()
# in-plane periodicity check of the 77 A supercell: are atom columns commensurate with the box?
pos = cell.get_scaled_positions()
for ax, name in ((0, 'x'), (1, 'y')):
    u = np.unique(np.round(pos[:, ax] * cell.cell[ax, ax], 3))
    d = np.diff(u); out[f'cif_{name}_min_spacing'] = float(d[d > 1e-3].min()) if len(d) else None
    out[f'cif_{name}_wrap_gap'] = float(cell.cell[ax, ax] - u.max() + u.min())
print('cif', out['cif_cell'], {k: v for k, v in out.items() if k.startswith('cif_')})

pot = abtem.Potential(cell, sampling=0.115, slice_thickness=3.8)
probe = abtem.Probe(energy=300e3, semiangle_cutoff=30.0)
probe.grid.match(pot)
lam = get_EM_constants(300, 'wavelength')
out['wavelength_A'] = lam
out['sim_gpts'] = pot.gpts
out['sim_extent'] = pot.extent
out['expected_dk_mrad'] = [lam / e * 1e3 for e in pot.extent]
out['antialias_cutoff_mrad'] = probe.cutoff_angles if hasattr(probe, 'cutoff_angles') else None
print('gpts', pot.gpts, 'extent', pot.extent, 'dk', out['expected_dk_mrad'], 'cutoff', out['antialias_cutoff_mrad'])

# ---------- 3. thickness quantisation ----------
c = cell.cell[2, 2]
ts = [10, 12, 15, 20, 77.3, 78, 100, 200]
out['thickness_quantised'] = {t: float(np.ceil(t / c) * c) for t in ts}
print('thickness ->', out['thickness_quantised'])

# ---------- 4. raw sim + resample conservation ----------
dev = 'gpu'
t0 = time.time()
p = dict(base)
raw = simulate_cbed(100, 0, 0, p, device_simu=dev, scan_coords=[[35, 35], [40, 40]])
t_sim = time.time() - t0
# also get the angular sampling + shape abTEM produces
pot2 = abtem.Potential(cell * (1, 1, 1), sampling=0.115, slice_thickness=3.8)
w = abtem.Probe(energy=300e3, semiangle_cutoff=30.0); w.grid.match(pot2)
dp = w.build().diffraction_patterns(max_angle=40.1)
out['raw_shape'] = raw.shape; out['raw_angular_sampling'] = dp.angular_sampling; out['raw_sum'] = float(raw.sum()); out['t_sim_s'] = t_sim
s_A = out['A']['mrad_per_px']
res = resample_to_angular_grid(raw, dp.angular_sampling, (80, 80), s_A)
# intensity expected inside the common window
n = raw.shape[-1]
k = (np.arange(n) - n // 2) * dp.angular_sampling[0]
win = (np.abs(k) <= 40 * s_A)
out['resampled_sum'] = float(res.sum()); out['raw_sum_in_window'] = float(raw[np.ix_(win, win)].sum())
out['out_grid_half_width_mrad'] = 40 * s_A; out['sim_half_width_mrad'] = float(np.abs(k).max() + dp.angular_sampling[0] / 2)
# edge pixels partially outside sim support
out['resampled_edge_row_over_next'] = float(res[0].sum() / res[1].sum())
print('resample', {kk: out[kk] for kk in ('raw_shape', 'raw_angular_sampling', 'raw_sum', 'resampled_sum', 'raw_sum_in_window', 'out_grid_half_width_mrad', 'sim_half_width_mrad', 'resampled_edge_row_over_next', 't_sim_s')})

# ---------- 5. axis convention: which array axis does tilt_x act on? ----------
# Use pure-vacuum-like probe + thick crystal at tilt; compare intensity COM shift along each axis
r0 = simulate_cbed(150, 0, 0, p, device_simu=dev, scan_coords=[[35, 35], [40, 40]])
rx = simulate_cbed(150, 8, 0, p, device_simu=dev, scan_coords=[[35, 35], [40, 40]])
ry = simulate_cbed(150, 0, 8, p, device_simu=dev, scan_coords=[[35, 35], [40, 40]])
def asym(img):
    n0, n1 = img.shape
    a0 = (img[n0 // 2 + 1:].sum() - img[:n0 // 2].sum()) / img.sum()   # along axis -2 (rows)
    a1 = (img[:, n1 // 2 + 1:].sum() - img[:, :n1 // 2].sum()) / img.sum()  # along axis -1 (cols)
    return float(a0), float(a1)
out['asym_tilt0'] = asym(r0); out['asym_tiltx8'] = asym(rx); out['asym_tilty8'] = asym(ry)
print('asym (rows, cols): t0', out['asym_tilt0'], 'tx', out['asym_tiltx8'], 'ty', out['asym_tilty8'])

# ---------- 6. blur: sum conservation & physical width ----------
b = ndimage.gaussian_filter(res, 1)
out['blur_sum_ratio'] = float(b.sum() / res.sum())
out['blur_sigma_mrad_A'] = s_A; out['blur_sigma_mrad_B'] = out['B']['mrad_per_px']

# ---------- 7. scan window vs unit cell ----------
out['scan_window_A'] = 5.0

np.save(os.environ.get('BOTT_SCRATCH', '/tmp') + '/sim_t100.npy', res)
np.save(os.environ.get('BOTT_SCRATCH', '/tmp') + '/sim_raw_t100.npy', raw)
np.save(os.environ.get('BOTT_SCRATCH', '/tmp') + '/sim_t150_tilts.npy', np.stack([r0, rx, ry]))
json.dump(out, open(os.environ.get('BOTT_SCRATCH', '/tmp') + '/probe_results.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('done')
