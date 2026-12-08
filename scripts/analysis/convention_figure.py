"""One figure that shows BOTT's diffraction / tilt / rotation convention is consistent end to end.

Rows
  1  tilt sign: PACBED contrast moves +row for +tilt_y and +col for +tilt_x (BOTT simulator, theta = 0)
  2  theta: upright crystal + pattern rotation (forward model) == rotated atoms (independent route)
  3  cross-simulator: quanpty synthetic PACBED vs BOTT at the truth and at the wrong-sign alternatives
  4  experimental frame: [001] direction of the MEP (PtyRAD) object and of the PACBED, theta from the MEP FFT

    python scripts/analysis/convention_figure.py --out fig.png --cache ~/scratch/bott-runs/figs/convention_cache.npz \
        --mep ~/scratch/bott-data/mep/model_iter0200.hdf5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
from _style import DIV, SERIES, TEXT2, plt, setup  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def hp(P, s=3):
    return P - gaussian_filter(P, s)


def shift_mrad(P, P0, mpp, r):
    n = P.shape[0]
    yy, xx = np.mgrid[:n, :n]
    m = (yy - n / 2) ** 2 + (xx - n / 2) ** 2 < r ** 2
    C = fftconvolve(hp(P) * m, (hp(P0) * m)[::-1, ::-1], mode="full")
    i = np.unravel_index(np.argmax(C), C.shape)
    sub = []
    for ax in range(2):
        lo = list(i); hi = list(i); lo[ax] -= 1; hi[ax] += 1
        a, b, c = C[tuple(lo)], C[i], C[tuple(hi)]
        sub.append(i[ax] + 0.5 * (a - c) / (a - 2 * b + c))
    return (np.array(sub) - (n - 1)) * mpp


def sim_cfg(cif, **over):
    from bott.config import DEFAULTS, deep_merge
    cfg = deep_merge(DEFAULTS, {"specimen": {"cif": str(cif)}})
    for k, v in over.items():
        sec, key = k.split("__", 1)
        cfg = deep_merge(cfg, {sec: {key: v}})
    return cfg


def compute(a):
    from bott.config import load_config
    from bott.conventions import detector_to_crystal_tilt
    from bott.detector import Detector
    from bott.pipeline import Problem
    from bott.simulation import Simulator
    out = {}
    # row 1 + 2: small BOTT simulations
    base = dict(specimen__extent_A=[46.0, 46.0], simulation__lateral_sampling_A=0.12,
                simulation__thickness={"max_A": 150.0, "every_n_slices": 1})
    det = Detector((64, 64), 0.5, (31.5, 31.5), oversample=4)
    up = Simulator(sim_cfg(REPO / "data/si/Si_110.cif", **base), 50.0)
    for key, (ty, tx) in {"t00": (0, 0), "ty+": (3, 0), "tx+": (0, 3), "ty-": (-3, 0), "tx-": (0, -3)}.items():
        st = up.stack(ty, tx, 150.0)
        out[key] = _np(det(st.patterns[-1:], st.sampling_mrad, 0.0))[0]
    th, tau = 30.0, (2.0, -1.0)
    det2 = Detector((64, 64), 1.0, (31.5, 31.5), oversample=4)
    st = up.stack(*detector_to_crystal_tilt(*tau, th), 100.0)
    i100 = int(np.argmin(np.abs(st.thickness_A - 100.0)))
    out["fm_rot"] = _np(det2(st.patterns[i100:i100 + 1], st.sampling_mrad, th))[0]
    st0 = up.stack(*tau, 100.0)
    out["upright"] = _np(det2(st0.patterns[i100:i100 + 1], st0.sampling_mrad, 0.0))[0]
    rot = Simulator(sim_cfg(REPO / "data/si/Si_110.cif", **base, simulation__scan={
        "mode": "window", "start_A": [17.0, 17.0], "end_A": [29.0, 29.0], "step_A": 0.4}), 50.0, rotate_atoms_deg=th)
    st = rot.stack(*tau, 100.0)
    out["atoms_rot"] = _np(det2(st.patterns[-1:], st.sampling_mrad, 0.0))[0]
    # row 3: quanpty synthetic
    truth = json.loads(Path(a.synthetic, "truth.json").read_text())
    pr = Problem(load_config(REPO / "configs/synthetic_si_quanpty.yaml"))
    T, ty, tx, th3 = 199.7, truth["tilt_y_mrad"], truth["tilt_x_mrad"], truth["inplane_rotation_deg"]
    variants = {"BOTT convention": (ty, tx, th3), "theta -> -theta": (ty, tx, -th3), "tilt -> -tilt": (-ty, -tx, th3),
                "swap tilt_y/tilt_x": (tx, ty, th3), "(ty, tx) -> (-tx, -ty)": (-tx, -ty, th3)}
    losses = {}
    for k, (y, x, t3) in variants.items():
        tt, l = pr.loss_stack(y, x, t3, t_stop=260)
        losses[k] = (float(np.interp(T, tt, l)), float(l.min()), float(tt[np.argmin(l)]))
    out["q_target"] = pr.target
    out["q_bott"] = pr.fm.pattern(T, ty, tx, th3)
    out["q_losses"] = json.dumps(losses)
    # row 4: experiment + MEP
    import h5py
    with h5py.File(Path(a.mep).expanduser(), "r") as ck:
        dx = float(ck["model_attributes"]["dx"][()])
        objp = ck["optimizable_tensors"]["objp"][()].sum(0)
        pos = ck["model_attributes"]["crop_pos"][()] + ck["optimizable_tensors"]["probe"].shape[-1] // 2
    r0, r1 = pos[:, 0].min() + 10, pos[:, 0].max() - 10
    c0, c1 = pos[:, 1].min() + 10, pos[:, 1].max() - 10
    zs = objp[3:26, r0:r1, c0:c1].sum(0)
    zs = zs - zs.mean()
    n = 2048
    win = np.outer(np.hanning(zs.shape[0]), np.hanning(zs.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(zs * win, s=(n, n)))) ** 2
    k = (np.arange(n) - n // 2) / (n * dx)
    KY, KX = np.meshgrid(k, k, indexing="ij")
    K = np.hypot(KY, KX)
    angs = []
    for d in (5.431 / 4,):                               # 004, parallel to [001]
        ring = np.abs(K * 1.03 - 1 / d) < 0.06 / d      # MEP spacings are ~3 % large (scan-step calibration)
        Fr = np.where(ring, F, 0)
        for _ in range(2):
            i = np.unravel_index(np.argmax(Fr), F.shape)
            sl = (slice(i[0] - 6, i[0] + 7), slice(i[1] - 6, i[1] + 7))
            w = F[sl]
            cy, cx = (KY[sl] * w).sum() / w.sum(), (KX[sl] * w).sum() / w.sum()
            angs.append(np.degrees(np.arctan2(-cy, cx)) % 180)
            Fr[i[0] - 20:i[0] + 21, i[1] - 20:i[1] + 21] = 0
    out["mep_zsum"] = zs
    out["mep_theta"] = float(np.mean(angs))
    out["mep_dx"] = dx
    cfg = load_config(REPO / "configs/si_1758.yaml")
    pe = Problem(cfg)
    out["exp"] = pe.target
    out["exp_center"] = np.array(pe.exp.center_px)
    out["exp_sim"] = pe.fm.pattern(228.0, -0.1, 2.4, out["mep_theta"])
    return out


def eq(P):
    """Histogram-equalised display (rank transform): shows the weak contrast inside and outside the BF disk."""
    from skimage.exposure import equalize_hist
    return equalize_hist(np.asarray(P, float), nbins=4096)


def arrow(ax, c, ang_deg, L, color, label=None):
    """Arrow from c=(row, col) at a CCW-as-displayed angle from +col."""
    t = np.deg2rad(ang_deg)
    ax.annotate("", xy=(c[1] + L * np.cos(t), c[0] - L * np.sin(t)), xytext=(c[1], c[0]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    if label:
        ax.text(c[1] + 1.12 * L * np.cos(t), c[0] - 1.12 * L * np.sin(t), label, color=color, fontsize=8,
                ha="center", va="center")


def plot(d, out):
    setup()
    fig, axs = plt.subplots(4, 4, figsize=(15, 15.5), constrained_layout=True)
    # row 1
    P0 = d["t00"]
    ax = axs[0]
    sh = {}
    for j, key in enumerate(["ty+", "tx+"]):
        dd = hp(d[key]) - hp(P0)
        m = np.percentile(np.abs(dd), 99.5)
        ax[j].imshow(dd, cmap=DIV, vmin=-m, vmax=m)
        ax[j].set_title({"ty+": "tilt (+3, 0) − tilt 0\n(high-passed)", "tx+": "tilt (0, +3) − tilt 0\n(high-passed)"}[key])
    for key in ["ty+", "tx+", "ty-", "tx-"]:
        sh[key] = shift_mrad(d[key], P0, 0.5, 40)
    ax[2].imshow(eq(P0), cmap="gray")
    ax[2].set_title("P₀: t 150 Å, tilt 0, θ 0\narrows: measured shifts ×3")
    c = (31.5, 31.5)
    for i, key in enumerate(["ty+", "tx+", "ty-", "tx-"]):
        v = sh[key] / 0.5 * 3                            # exaggerate x3 for display
        ax[2].annotate("", xy=(c[1] + v[1], c[0] + v[0]), xytext=(c[1], c[0]),
                       arrowprops=dict(arrowstyle="-|>", color=SERIES[i], lw=2))
    ax[3].axis("off")
    txt = "measured contrast shift (row, col), mrad\n(cross-correlation, sub-pixel)\n\n"
    for i, (key, lab) in enumerate([("ty+", "tilt_y = +3"), ("tx+", "tilt_x = +3"), ("ty-", "tilt_y = −3"),
                                    ("tx-", "tilt_x = −3")]):
        txt += f"{lab}:  ({sh[key][0]:+.2f}, {sh[key][1]:+.2f})\n"
    txt += "\n+tilt_y → +row (down), +tilt_x → +col (right)\n= PtyRAD object-tilt convention"
    ax[3].text(0, 0.95, txt, va="top", fontsize=8.5, family="monospace", transform=ax[3].transAxes)
    for i, lab in enumerate(["+tilt_y", "+tilt_x", "−tilt_y", "−tilt_x"]):
        ax[3].plot([], [], color=SERIES[i], label=lab)
    ax[3].legend(loc="lower left", fontsize=8)
    # row 2
    ax = axs[1]
    A, B, U = d["fm_rot"], d["atoms_rot"], d["upright"]
    vm = np.sqrt(np.percentile(B, 99.8))
    ax[0].imshow(eq(U), cmap="gray"); ax[0].set_title("upright crystal\ntilt (2, −1), t 100 Å")
    arrow(ax[0], (31.5, 31.5), 0, 22, SERIES[3], "[001]")
    ax[1].imshow(eq(A), cmap="gray")
    ax[1].set_title("forward model, θ = +30°\n(upright, tilt R(−θ)τ, pattern +θ)")
    arrow(ax[1], (31.5, 31.5), 30, 22, SERIES[3], "[001]")
    ax[2].imshow(eq(B), cmap="gray"); ax[2].set_title("atoms rotated +30°\ntilt (2, −1)")
    arrow(ax[2], (31.5, 31.5), 30, 22, SERIES[3], "[001]")
    dd = A - B
    m = np.percentile(np.abs(dd), 99.5)
    im = ax[3].imshow(dd, cmap=DIV, vmin=-m, vmax=m)
    ax[3].set_title(f"forward model − rotated atoms\nrel. L1 = {np.abs(dd).sum() / B.sum():.2%}")
    fig.colorbar(im, ax=ax[3], shrink=0.7)
    # row 3
    ax = axs[2]
    Q, S = d["q_target"], d["q_bott"]
    vm = np.sqrt(np.percentile(Q, 99.8))
    ax[0].imshow(eq(Q), cmap="gray"); ax[0].set_title("quanpty synthetic\nt 199.7 Å, tilt (1.2, −2.1), θ 35°")
    ax[1].imshow(eq(S), cmap="gray"); ax[1].set_title("BOTT forward model\nsame parameters")
    dd = S - Q
    m = np.percentile(np.abs(dd), 99.5)
    im = ax[2].imshow(dd, cmap=DIV, vmin=-m, vmax=m)
    ax[2].set_title(f"BOTT − quanpty\nR = {(dd ** 2).sum() / (Q ** 2).sum():.4f}")
    fig.colorbar(im, ax=ax[2], shrink=0.7)
    L = json.loads(str(d["q_losses"]))
    names = list(L)
    vals = [L[k][1] for k in names]
    ax[3].barh(range(len(names)), vals, color=[SERIES[0]] + ["#b3b3b3"] * (len(names) - 1), height=0.6)
    for i, k in enumerate(names):
        ax[3].text(vals[i], i, f"  {vals[i]:.3f} (t* {L[k][2]:.0f} Å)", va="center")
    ax[3].set_yticks(range(len(names)), names)
    ax[3].invert_yaxis()
    ax[3].set_xlabel("loss (best over thickness)")
    ax[3].set_xlim(0, max(vals) * 1.6)
    ax[3].set_title("loss vs quanpty target\nfor each convention")
    for a_ in list(axs[0][:3]) + list(axs[1]) + list(axs[2][:3]):
        a_.set_xticks([]); a_.set_yticks([])
    # row 4
    ax = axs[3]
    zs = d["mep_zsum"]
    th = float(d["mep_theta"])
    ax[0].imshow(zs, cmap="gray")
    cz = (zs.shape[0] / 2, zs.shape[1] / 2)
    arrow(ax[0], cz, th, zs.shape[0] * 0.35, SERIES[3], "[001]")
    ax[0].set_title(f"MEP object (PtyRAD, z-sum)\n[001] at {th:.1f}° CCW from +col")
    E, S = d["exp"], d["exp_sim"]
    c = d["exp_center"]
    vm = np.sqrt(np.percentile(E, 99.8))
    ax[1].imshow(eq(E), cmap="gray")
    arrow(ax[1], c, th, 30, SERIES[3], "[001]")
    ax[1].set_title("Si 1758 PACBED\n(raw 4D mean, no flip)")
    ax[2].imshow(eq(S), cmap="gray")
    arrow(ax[2], c, th, 30, SERIES[3], "[001]")
    ax[2].set_title(f"BOTT at MEP values\nt 228 Å, tilt (−0.1, 2.4), θ {th:.1f}°")
    dd = S - E
    m = np.percentile(np.abs(dd), 99.5)
    im = ax[3].imshow(dd, cmap=DIV, vmin=-m, vmax=m)
    ax[3].set_title(f"BOTT − exp\nR = {(dd ** 2).sum() / (E ** 2).sum():.4f}")
    fig.colorbar(im, ax=ax[3], shrink=0.7)
    for a_ in axs[3]:
        a_.set_xticks([]); a_.set_yticks([])
    for r, t in enumerate(["1  tilt sign", "2  in-plane rotation θ", "3  cross-simulator (quanpty)",
                           "4  experiment frame (PtyRAD MEP)"]):
        axs[r][0].set_ylabel(t, fontsize=10, color=TEXT2)
    fig.text(0.01, -0.01, "Pattern panels: histogram-equalised display. Difference panels: linear, symmetric diverging "
             "scale. R = Σ(sim − ref)² / Σ ref².", fontsize=8, color=TEXT2)
    fig.savefig(out)
    print("tilt shifts (mrad):", {k: np.round(v, 2).tolist() for k, v in sh.items()})
    print("MEP theta:", th, " quanpty losses:", L)
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mep", default="~/scratch/bott-data/mep/model_iter0200.hdf5")
    ap.add_argument("--synthetic", default=str(Path("~/scratch/bott-data/synthetic/si110_q1").expanduser()))
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    cache = Path(a.cache).expanduser()
    if a.recompute or not cache.exists():
        d = compute(a)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **d)
    d = dict(np.load(cache, allow_pickle=True))
    plot(d, a.out)


if __name__ == "__main__":
    main()
