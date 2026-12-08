import os, sys, json, base64, io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
sys.path.insert(0, '.')
from bott.legacy.io import load_tif
from bott.legacy.utils import measure_bf_disk_radius
from bott.legacy.physics_models import resample_to_angular_grid
import abtem

SP = os.environ.get('BOTT_SCRATCH', '/tmp') + '/'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'figure.dpi': 130})
figs = {}
def save(name, fig):
    buf = io.BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight'); plt.close(fig)
    figs[name] = base64.b64encode(buf.getvalue()).decode()

gt = load_tif('data/A_1758_PACBED_rotated_cropped_corner57mrad.tif').astype(float)
vac = load_tif('data/A_1750_vac_PACBED_rotated_cropped_corner57mrad.tif').astype(float)
r = measure_bf_disk_radius(vac); s = 30.0 / r
M = gt.shape[0]; ext = np.array([-M / 2, M / 2, M / 2, -M / 2]) * s

# ---- Fig 1: experimental inputs with calibration ----
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
ax[0].imshow(vac, extent=ext, cmap='gray'); ax[0].set_title(f'vacuum ref (A crop, {M}x{M})')
th = np.linspace(0, 2 * np.pi, 200)
ax[0].plot(30 * np.cos(th), 30 * np.sin(th), 'r--', lw=0.8); ax[0].text(-38, -35, f'r={r:.2f}px -> {s:.4f} mrad/px', color='y', fontsize=7)
ax[1].imshow(gt ** 0.5, extent=ext, cmap='inferno'); ax[1].set_title('exp PACBED (sqrt)  1758, A crop')
B = load_tif('data/B_1758_PACBED_rotated_cropped.tif').astype(float); MB = B.shape[0]
extB = np.array([-MB / 2, MB / 2, MB / 2, -MB / 2]) * s
ax[2].imshow(B ** 0.5, extent=extB, cmap='inferno'); ax[2].set_title(f'B crop {MB}x{MB} (A = B[16:96,16:96])')
ax[2].add_patch(plt.Rectangle((-40, -40), 80, 80, fill=False, ec='w', lw=0.8, ls='--'))
for a in ax: a.set_xlabel('k (mrad), axis -1'); a.set_ylabel('k (mrad), axis -2')
save('exp', fig)

# ---- Fig 2: sim chain raw -> resampled -> blurred vs exp ----
raw = np.load(SP + 'sim_raw_t100.npy')  # this is already resampled by simulate_cbed? no: raw is simulate_cbed output without output_shape -> abTEM grid
n = raw.shape[0]; dk = 0.25437672141560114
res = resample_to_angular_grid(raw, (dk, 0.25455932173108814), (M, M), s)
blur = ndimage.gaussian_filter(res, 1)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
e_raw = np.array([-n // 2, n - n // 2, n - n // 2, -n // 2]) * dk
ax[0].imshow(raw ** 0.5, extent=e_raw, cmap='inferno'); ax[0].set_title(f'1. abTEM {n}x{n}\n@ {dk:.3f} mrad/px (t=100 A)')
ax[1].imshow(res ** 0.5, extent=ext, cmap='inferno'); ax[1].set_title(f'2. resampled {M}x{M}\n@ {s:.3f} mrad/px')
ax[2].imshow(blur ** 0.5, extent=ext, cmap='inferno'); ax[2].set_title('3. gaussian_filter\nsigma = 1 px')
ax[3].imshow(gt ** 0.5, extent=ext, cmap='inferno'); ax[3].set_title('exp A (target)\n')
for a in ax: a.set_xlabel('mrad')
save('simchain', fig)

# ---- Fig 3: blur sigma fit on the vacuum disk edge ----
pr = abtem.Probe(energy=300e3, semiangle_cutoff=30.0, extent=77.3, sampling=0.115)
dp = pr.build().diffraction_patterns(max_angle=40.1).compute()
arr = np.asarray(dp.array); asamp = dp.angular_sampling
v_res = resample_to_angular_grid(arr, asamp, (M, M), s)
vn = vac / vac.sum()
yy, xx = np.indices((M, M)); cy, cx = (M - 1) / 2, (M - 1) / 2
rad = np.hypot(yy - cy, xx - cx)
def radial(img):
    bins = np.arange(0, 40, 0.5); idx = np.digitize(rad.ravel(), bins)
    return bins, np.array([img.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins) + 1)])
sigmas = np.arange(0, 3.01, 0.25); errs = []
edge = (rad > 22) & (rad < 38)
for sg in sigmas:
    b = ndimage.gaussian_filter(v_res, sg) if sg > 0 else v_res
    b = b / b.sum()
    errs.append(float(np.sum((b - vn)[edge] ** 2)))
best = sigmas[int(np.argmin(errs))]
# also a joint scan over sampling scale (calibration) to see if the 50% threshold radius is consistent
scales = np.linspace(0.97, 1.03, 13); joint = np.zeros((len(scales), len(sigmas)))
for i, sc in enumerate(scales):
    vr = resample_to_angular_grid(arr, asamp, (M, M), s * sc)
    for j, sg in enumerate(sigmas):
        b = ndimage.gaussian_filter(vr, sg) if sg > 0 else vr; b = b / b.sum()
        joint[i, j] = np.sum((b - vn)[edge] ** 2)
bi, bj = np.unravel_index(np.argmin(joint), joint.shape)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for sg, c in [(0, 'gray'), (1, 'tab:blue'), (best, 'tab:red')]:
    b = ndimage.gaussian_filter(v_res, sg) if sg > 0 else v_res
    bb, pp = radial(b / b.sum()); ax[0].plot(bb * s, pp, color=c, label=f'sim, sigma={sg:g}px')
bb, pp = radial(vn); ax[0].plot(bb * s, pp, 'k.', ms=3, label='exp vacuum')
ax[0].set_xlim(22, 38); ax[0].set_xlabel('mrad'); ax[0].set_ylabel('norm. intensity'); ax[0].legend(fontsize=7); ax[0].set_title('BF disk edge, radial average')
ax[1].plot(sigmas, errs, 'o-'); ax[1].axvline(1, color='tab:blue', ls=':'); ax[1].set_xlabel('blur sigma (px)'); ax[1].set_ylabel('edge SSE'); ax[1].set_title(f'best sigma = {best:g} px at calibrated sampling')
im = ax[2].imshow(np.log10(joint), aspect='auto', origin='lower', extent=[sigmas[0], sigmas[-1], scales[0], scales[-1]])
ax[2].plot(sigmas[bj], scales[bi], 'r+'); ax[2].set_xlabel('sigma (px)'); ax[2].set_ylabel('mrad/px scale vs BF calib'); ax[2].set_title(f'joint fit: scale={scales[bi]:.3f}, sigma={sigmas[bj]:g}')
plt.colorbar(im, ax=ax[2], label='log10 SSE')
save('blurfit', fig)
blur_fit = dict(best_sigma=float(best), joint_scale=float(scales[bi]), joint_sigma=float(sigmas[bj]), errs=errs, sigmas=sigmas.tolist())

# ---- Fig 4: scan-window artefact ----
t = np.load(SP + 'sim_t150_tilts.npy')
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for a, img, ttl in zip(ax, t, ['tilt (0,0)', 'tilt_x = +8 mrad', 'tilt_y = +8 mrad']):
    anti = img - img[::-1, ::-1]
    v = np.abs(anti).max(); a.imshow(anti, cmap='RdBu_r', vmin=-v, vmax=v, extent=e_raw)
    a.set_title(f'{ttl}: I(k) - I(-k)\n(t=150 A, 5x5 A scan window)'); a.set_xlabel('mrad, axis -1 (tilt_y)'); a.set_ylabel('mrad, axis -2 (tilt_x)')
save('asym', fig)

# ---- Fig 5: thickness staircase ----
c = 7.7339493065294915
tt = np.linspace(10, 120, 1000)
fig, ax = plt.subplots(figsize=(4.5, 2.8))
ax.plot(tt, np.ceil(tt / c) * c, lw=1.2); ax.plot(tt, tt, 'k:', lw=0.8)
ax.set_xlabel('BO thickness input (A)'); ax.set_ylabel('simulated thickness (A)'); ax.set_title('ceil(t / c) * c, c = 7.734 A')
save('thick', fig)

json.dump(dict(figs=figs, blur_fit=blur_fit), open(SP + 'figs.json', 'w'))
print(json.dumps(blur_fit))
