"""Large-tilt error of BOTT's tilted paraxial propagator, against an exact (Ewald-sphere) reference.

BOTT / abTEM tilt the object by shearing it: the Fresnel propagator exp(-i pi lambda dz k^2) times the tilt phase
exp(-2 pi i dz k . tan(theta)), with an untilted probe. Under the paraxial approximation this is a Galilean transform
of a tilted incident beam on an untilted crystal, so the approximation being tested is the paraxial one.

Reference: the untilted crystal, the probe aperture shifted to the beam tilt (an integer number of k-pixels, so the
tilt is quantised to the canvas angular sampling), and the exact propagator
exp(2 pi i dz (sqrt(1/lambda^2 - k^2) - 1/lambda)). The reference pattern is shifted back by the same k-pixels, so the
beam axis is the pattern centre as in BOTT. Same potential (static), slices, scan and antialias aperture.

For each tilt magnitude (along a fixed crystal-frame direction) the paraxial engine is run at the tilt and at
+-0.5, +-1 mrad along the direction. Reported, inside the comparison radius about the beam axis, per exit plane:
    rel_l1(paraxial(theta) vs exact(theta)); the same between paraxial(theta) and paraxial(theta +- 0.5) for scale;
    tilt bias: the paraxial tilt (parabola through the 5) that best matches the exact pattern;
    thickness bias: the paraxial exit plane that best matches the exact pattern at theta.

    python scripts/synthetic/paraxial_tilt_error.py --tilts 0 20 30 40 50 --out paraxial.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "synthetic"))


def exact_probe_patch(eng, n_shift_ab, sign):
    """Replace eng.probe by the tilted-beam / exact-propagator reference (beam shifted by sign * n_shift_ab k-px)."""
    from abtem.core.grid import spatial_frequencies
    xp = eng.xp
    pk0, w, _, _, dz = eng.probe(0.0, 0.0)
    kx, ky = spatial_frequencies(eng.gpts, eng.sampling, xp=np)
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    lam = eng.wavelength
    prop = np.exp(2j * np.pi * dz * (np.sqrt(np.maximum(1 / lam ** 2 - k2, 0)) - 1 / lam)) * eng.antialias.get()
    s = tuple(int(sign * n) for n in n_shift_ab)
    pk = xp.roll(pk0, s, axis=(-2, -1))
    out = (pk, w, xp.asarray(prop.astype(np.complex64)), (0.0, 0.0), dz)
    eng.probe = lambda ty, tx: out
    return s


def rel_l1(a, b, m):
    return float(np.abs(a - b)[..., m].sum(-1) / np.abs(b)[..., m].sum(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif", default=str(REPO / "data/si/Si_110.cif"))
    ap.add_argument("--tilts", type=float, nargs="+", default=[0, 20, 30, 40, 50])
    ap.add_argument("--direction", type=float, nargs=2, default=[-0.9, 0.436], help="crystal-frame (y, x)")
    ap.add_argument("--t-max", type=float, default=600.0)
    ap.add_argument("--sampling", type=float, default=0.05)
    ap.add_argument("--extent", type=float, default=76.0)
    ap.add_argument("--max-angle", type=float, default=120.0)
    ap.add_argument("--radius", type=float, default=45.0, help="comparison radius about the beam axis [mrad]")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bf_thickness_curves import sim_config
    from bott.simulation import Simulator
    cfg = sim_config(a.cif, a.t_max, a.sampling, a.extent, 0.3, "gpu")
    cfg["simulation"]["thickness"]["every_n_slices"] = a.every
    sim = Simulator(cfg, a.max_angle)
    n = sim.n_slices_for(a.t_max)
    d = np.asarray(a.direction, float) / np.hypot(*a.direction)
    res = {"tilts": [], "args": vars(a)}
    arrays = {}
    for mag in a.tilts:
        t0 = time.time()
        eng = sim.fast_engine()
        dk = np.asarray(eng.angular_sampling)                             # abTEM (x, y) mrad per k-pixel
        ty, tx = mag * d
        # BOTT (y, x) tilt -> abTEM (x, y) k-pixels: BOTT row = abTEM axis -1 (abtem_to_yx swaps the last two axes)
        n_ab = np.rint(np.array([tx / dk[0], ty / dk[1]])).astype(int)
        tq = np.array([n_ab[1] * dk[1], n_ab[0] * dk[0]])                 # quantised (y, x) tilt
        par = {}
        for off in (-1.0, -0.5, 0.0, 0.5, 1.0):
            p = tq + off * d
            arr, thick, samp = eng.stack(float(p[0]), float(p[1]), n)
            par[off] = arr.get()
        ny, nx = par[0.0].shape[-2:]
        ky = (np.arange(ny) - ny // 2) * samp[0]
        kx = (np.arange(nx) - nx // 2) * samp[1]
        m = np.hypot(ky[:, None], kx[None, :]) <= a.radius
        best = None
        for sign in ((1,) if mag == 0 else (1, -1)):
            from bott.fastsim import FastEngine
            e2 = FastEngine(sim)                                          # own instance: the patch must not leak
            e2._T = eng._T                                                # share the transmission cache
            s_ab = exact_probe_patch(e2, n_ab, sign)
            ex, _, _ = e2.stack(0.0, 0.0, n)
            ex = np.roll(ex.get(), (-s_ab[1], -s_ab[0]), axis=(-2, -1))   # back to the beam axis, BOTT (y, x)
            err = rel_l1(par[0.0][-1], ex[-1], m)
            if best is None or err < best[0]:
                best = (err, sign, ex)
        _, sign, ex = best
        planes = []
        for j in range(1, len(thick)):
            e_par = rel_l1(par[0.0][j], ex[j], m)
            e_step = 0.5 * (rel_l1(par[0.5][j], par[0.0][j], m) + rel_l1(par[-0.5][j], par[0.0][j], m))
            offs = np.array(sorted(par))
            errs = np.array([rel_l1(par[o][j], ex[j], m) for o in offs])
            c2, c1, c0 = np.polyfit(offs, errs ** 2, 2)
            tilt_bias = float(-c1 / (2 * c2)) if c2 > 0 else float(offs[np.argmin(errs)])
            tb = [rel_l1(par[0.0][q], ex[j], m) for q in range(1, len(thick))]
            planes.append({"thickness_A": float(thick[j]), "rel_l1": e_par, "rel_l1_per_0p5mrad": e_step,
                           "tilt_bias_mrad": tilt_bias, "thickness_match_A": float(thick[1 + int(np.argmin(tb))])})
        res["tilts"].append({"mag": mag, "tilt_yx": tq.tolist(), "beam_shift_sign": sign, "planes": planes})
        arrays[f"exact_{mag:g}"] = ex[::3].astype(np.float32)
        arrays[f"paraxial_{mag:g}"] = par[0.0][::3].astype(np.float32)
        last = planes[-1]
        print(f"|tilt| {mag:4.0f} (q {np.hypot(*tq):.2f}) sign {sign:+d}: at {last['thickness_A']:.0f} A rel_l1 "
              f"{last['rel_l1']:.4f} (0.5 mrad step {last['rel_l1_per_0p5mrad']:.4f}), tilt bias "
              f"{last['tilt_bias_mrad']:+.2f} mrad, thickness match {last['thickness_match_A']:.0f} A "
              f"({time.time() - t0:.0f} s)", flush=True)
        for pl in planes[::max(1, len(planes) // 6)]:
            print(f"     t {pl['thickness_A']:5.0f}  rel_l1 {pl['rel_l1']:.4f}  step {pl['rel_l1_per_0p5mrad']:.4f}  "
                  f"tilt bias {pl['tilt_bias_mrad']:+.2f}  t match {pl['thickness_match_A']:.0f}", flush=True)
        Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(a.out, thickness_A=np.asarray(thick)[::3], **arrays)


if __name__ == "__main__":
    main()
