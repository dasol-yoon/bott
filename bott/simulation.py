"""abTEM wrapper: upright crystal, PtyRAD object tilt, output in BOTT's (ky, kx) convention.

One call returns the raw, position-averaged PACBED at every exit plane up to the requested thickness, on abTEM's
angular grid (zero frequency at index n//2 on each axis). For a static potential the potential is built once,
to ``simulation.thickness.max_A``, and kept on the device; each tilt then needs one multislice only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bott.conventions import abtem_to_yx, object_tilt_to_abtem

ELECTRON_REST_KEV = 510.99895


def wavelength_A(energy_eV):
    """Relativistic electron wavelength [A]."""
    e = energy_eV
    return 12.2642584 / np.sqrt(e * (1 + e / (2 * ELECTRON_REST_KEV * 1e3)))


def antialias_cutoff_mrad(energy_eV, sampling_A):
    """abTEM's anti-aliasing cutoff, 2/3 of Nyquist: lambda / (3 dx)."""
    return wavelength_A(energy_eV) / (3 * sampling_A) * 1e3


@dataclass
class SimStack:
    patterns: object          # (n_planes, ny, nx), numpy or cupy, float32; plane 0 is t = 0 (the incident probe)
    thickness_A: np.ndarray   # (n_planes,)
    sampling_mrad: tuple      # (dky, dkx)

    def numpy(self):
        p = self.patterns
        return p.get() if hasattr(p, "get") else np.asarray(p)


def read_cell(cif):
    import ase.io
    return ase.io.read(cif)


def layer_spacing(cell, tol=1e-3):
    """Smallest slice thickness that puts one atomic layer per slice: c / (number of distinct z positions)."""
    c = cell.cell.lengths()[2]
    z = np.unique(np.round(np.mod(cell.positions[:, 2], c) / tol) * tol)
    z = z[(z < c - tol)] if len(z) > 1 else z
    return c / max(len(z), 1)


def rotate_atoms_in_box(cell, reps, theta_deg):
    """Supercell of the crystal turned in-plane by theta (CCW as displayed, BOTT convention), cut to a periodic box.

    Used only for independent checks (ptyrad round trip, equivalence with pattern rotation). The box keeps the
    unrotated supercell size; atoms outside are discarded, so there are seams at the box edges, far from the scan.
    In (x, y) = (col, row) components, BOTT's R(theta) acting on (row, col) is the matrix [[c, s], [-s, c]].
    """
    from ase import Atoms
    box = (cell * reps).cell.lengths()
    big = cell * (int(np.ceil(reps[0] * 1.6)) + 2, int(np.ceil(reps[1] * 1.6 * box[0] / box[1])) + 2, reps[2])
    p = big.positions.copy()
    p[:, :2] -= big.cell.lengths()[:2] / 2
    t = np.deg2rad(theta_deg)
    x, y = p[:, 0].copy(), p[:, 1].copy()
    p[:, 0] = np.cos(t) * x + np.sin(t) * y          # (row, col)=(y, x):  [y', x'] = R(theta) [y, x]
    p[:, 1] = -np.sin(t) * x + np.cos(t) * y
    p[:, :2] += box[:2] / 2
    keep = (p[:, 0] >= 0) & (p[:, 0] < box[0]) & (p[:, 1] >= 0) & (p[:, 1] < box[1])
    return Atoms(numbers=big.numbers[keep], positions=p[keep], cell=box, pbc=True)


class Simulator:
    def __init__(self, cfg, max_angle_mrad, rotate_atoms_deg=0.0, detector_mrad_per_px=None):
        """detector_mrad_per_px: the detector pixel the patterns will be resampled to; with
        simulation.window_detect_pad auto it sets the detection k-step (none given: no padding)."""
        import abtem
        self.cfg = cfg
        sp, sm = cfg["specimen"], cfg["simulation"]
        self.sm = sm
        self.device = sm["device"]
        abtem.config.set({"device": self.device, "local_diagnostics.progress_bar": False,
                          "dask.chunk-size-gpu": "2048 MB"})
        import dask
        dask.config.set({"num_workers": 1})
        self.cell = read_cell(sp["cif"])
        a, b, c = self.cell.cell.lengths()
        self.cell_lengths = (a, b, c)
        dz = sm["slice_thickness_A"]
        self.dz = layer_spacing(self.cell) if dz == "auto" else float(dz)
        self.every = int(sm["thickness"]["every_n_slices"])
        self.t_max = float(sm["thickness"]["max_A"])
        self.n_slices_max = int(np.ceil(self.t_max / self.dz - 1e-9))
        nz = int(np.ceil(self.n_slices_max * self.dz / c - 1e-9))
        self.reps = (int(np.ceil(sp["extent_A"][0] / a - 1e-9)), int(np.ceil(sp["extent_A"][1] / b - 1e-9)), nz)
        self.rotate_atoms_deg = float(rotate_atoms_deg)
        self.max_angle = float(max_angle_mrad)
        self.detector_mrad_per_px = detector_mrad_per_px
        eff = (max(self.cell_lengths[i] / self.px_per_cell(i) for i in range(2))
               if sm.get("grid", "commensurate") == "commensurate" else sm["lateral_sampling_A"])
        cut = antialias_cutoff_mrad(sm["energy_eV"], eff)
        if self.max_angle > cut:
            need = wavelength_A(sm["energy_eV"]) / (3 * self.max_angle * 1e-3)
            raise ValueError(f"max angle {self.max_angle:.1f} mrad exceeds the anti-aliasing cutoff {cut:.1f} mrad at "
                             f"lateral_sampling_A = {sm['lateral_sampling_A']}; use lateral_sampling_A <= {need:.4f} "
                             f"or a smaller experimental crop")
        ph = sp["frozen_phonons"]
        self.phonons = bool(ph["enabled"])
        self._potential = None                       # static: built once, to t_max
        self._vacuum = None
        self.engine = sm.get("engine", "abtem")
        self._fast = None
        self._exact = None
        self._vacuum_exact = None

    # -- construction -------------------------------------------------------------------------------------------
    def atoms(self):
        if self.rotate_atoms_deg:
            return rotate_atoms_in_box(self.cell, self.reps, self.rotate_atoms_deg)
        return self.cell * self.reps

    def gpts(self):
        """Lateral grid with a whole number of pixels per unit cell along x and y.

        The sampled (slightly aliased) potential is then exactly periodic with the crystal lattice, so probe
        positions one lattice vector apart give identical CBEDs and a unit-cell scan keeps the crystal's
        symmetry (Si [110]: mirror error 4 % -> 1e-4 at 200 A, 0.15 A sampling).
        """
        return tuple(self.reps[i] * self.px_per_cell(i) for i in range(2))

    def px_per_cell(self, axis):
        """Pixels per unit cell along ``axis``: a multiple of the denominator q of the atoms' fractional coordinates
        (Si [110]: q = 4 along x, 2 along y), so every atom and every in-plane symmetry translation sits on the grid.
        """
        L = self.cell_lengths[axis]
        frac = np.mod(self.cell.get_scaled_positions()[:, axis], 1.0)
        q = next((q for q in range(1, 13) if np.allclose(np.round(frac * q), frac * q, atol=1e-3)), 1)
        return q * max(1, int(round(L / (q * self.sm["lateral_sampling_A"]))))

    def _build_potential(self, atoms_obj, exit_planes=True):
        import abtem
        sm = self.sm
        commensurate = sm.get("grid", "commensurate") == "commensurate" and not self.rotate_atoms_deg
        kw = {"gpts": self.gpts()} if commensurate else {"sampling": sm["lateral_sampling_A"]}
        return abtem.Potential(atoms_obj, slice_thickness=self.dz, parametrization=sm["parametrization"],
                               projection=sm["projection"], exit_planes=self.every if exit_planes else None, **kw)

    def potential(self):
        """Built potential to t_max, cached on the device. With frozen phonons: a list, one per configuration.

        Configurations displace every atom by an independent normal(0, sigma) along x, y and z (the abTEM
        FrozenPhonons model, directions 'xyz') with a seeded generator. They are built one at a time and averaged
        in :meth:`stack`, so memory grows with the number of configurations, not with the multislice graph.
        """
        if self._potential is None:
            if self.phonons:
                ph = self.cfg["specimen"]["frozen_phonons"]
                base = self.atoms()
                rng = np.random.default_rng(ph["seed"])
                pots = []
                for _ in range(int(ph["n_configs"])):
                    a = base.copy()
                    a.positions += rng.normal(0.0, float(ph["sigmas"]), a.positions.shape)
                    a.wrap()
                    pots.append(self._build_potential(a).build().compute(progress_bar=False))
                self._potential = pots
            else:
                self._potential = self._build_potential(self.atoms()).build().compute(progress_bar=False)
        return self._potential

    def _first_potential(self):
        p = self.potential()
        return p[0] if isinstance(p, list) else p

    def probe(self, tilt_y, tilt_x, grid_like):
        import abtem
        sm = self.sm
        p = abtem.Probe(energy=sm["energy_eV"], semiangle_cutoff=sm["semiangle_mrad"], defocus=sm["defocus_A"],
                        tilt=object_tilt_to_abtem(tilt_y, tilt_x), **(sm["aberrations"] or {}))
        p.grid.match(grid_like)
        return p

    def scan(self):
        import abtem
        s = self.sm["scan"]
        a, b, _ = self.cell_lengths
        ext = np.array([self.reps[0] * a, self.reps[1] * b])
        if s["mode"] == "window":
            return abtem.GridScan(start=s["start_A"], end=s["end_A"], sampling=s["step_A"])
        ncx, ncy = s["cells"]
        nx, ny = int(np.ceil(a / s["step_A"])) * ncx, int(np.ceil(b / s["step_A"])) * ncy
        start = np.floor(ext / 2 / [a, b]) * [a, b]                     # a lattice translation near the centre
        return abtem.GridScan(start=tuple(start), end=tuple(start + [ncx * a, ncy * b]), gpts=(nx, ny), endpoint=False)

    # -- outputs ------------------------------------------------------------------------------------------------
    def n_slices_for(self, t_stop):
        n = int(np.ceil(min(t_stop, self.t_max) / self.dz - 1e-9))
        n = int(np.ceil(n / self.every) * self.every)
        return max(self.every, min(n, self.n_slices_max))

    def window_px(self):
        """``simulation.window_px`` with ``auto`` resolved: the round-8 rule for the probe spread to t_max
        (bott.initial_guess.window_px), or None (full canvas) when that would not be smaller than the canvas."""
        wp = self.sm.get("window_px")
        if wp != "auto":
            return wp
        from bott.initial_guess import window_px
        if self.sm.get("grid", "commensurate") == "commensurate" and not self.rotate_atoms_deg:
            canvas = self.gpts()
            dx = max(self.cell_lengths[i] / self.px_per_cell(i) for i in range(2))
        else:
            dx = float(self.sm["lateral_sampling_A"])
            canvas = tuple(int(np.ceil(self.reps[i] * self.cell_lengths[i] / dx)) for i in range(2))
        w = window_px(self.t_max, dx, float(self.sm["semiangle_mrad"]))
        return None if w >= min(canvas) else w

    def fast_engine(self):
        """The :class:`bott.fastsim.FastEngine` of ``simulation.engine: cupy`` (built on first use)."""
        if self._fast is None:
            from bott.fastsim import FastEngine
            self._fast = FastEngine(self, window_px=self.window_px())
        return self._fast

    def exact_engine(self):
        """A full-canvas FastEngine sharing this simulator's potential (the window engine's exact reference)."""
        if self.window_px() is None:
            return self.fast_engine()
        if self._exact is None:
            from bott.fastsim import FastEngine
            self._exact = FastEngine(self, window_px=None)
        return self._exact

    def vacuum(self, exact=False):
        """The incident probe's diffraction pattern (thickness 0), same grid as stack(). exact: the full-canvas
        engine's (differs from a window engine's, whose coarser k-grid softens the disk edge)."""
        if exact and self.engine == "cupy" and self.window_px() is not None:
            if self._vacuum_exact is None:
                self._vacuum_exact = self.exact_engine().vacuum()
            return self._vacuum_exact
        if self._vacuum is None and self.engine == "cupy":
            self._vacuum = self.fast_engine().vacuum()
        if self._vacuum is None:
            pot = self._first_potential()
            pr = self.probe(0.0, 0.0, pot)
            dp = pr.build().diffraction_patterns(max_angle=self.max_angle).compute(progress_bar=False)
            self._vacuum = (abtem_to_yx(dp.array), dp.angular_sampling[::-1])
        return self._vacuum

    def stack(self, tilt_y, tilt_x, t_stop=None, exact=False) -> SimStack:
        """Position-averaged PACBED at every exit plane in [0, t_stop], crystal frame, object tilt (tilt_y, tilt_x).
        With frozen phonons, also averaged over the configurations. exact: the full canvas even with a window."""
        t_stop = self.t_max if t_stop is None else float(t_stop)
        pots = self.potential()
        pots = pots if isinstance(pots, list) else [pots]
        n = self.n_slices_for(t_stop)
        if self.engine == "cupy":
            eng = self.exact_engine() if exact else self.fast_engine()
            return SimStack(*eng.stack(tilt_y, tilt_x, n))
        acc, thick, samp = None, None, None
        for pot in pots:
            arr, thick, samp = self._stack_one(pot[:n], tilt_y, tilt_x)
            acc = arr if acc is None else acc + arr
        return SimStack(acc / len(pots), thick, samp)

    def _stack_one(self, sub, tilt_y, tilt_x):
        probe = self.probe(tilt_y, tilt_x, sub)
        dp = probe.multislice(sub, scan=self.scan()).diffraction_patterns(max_angle=self.max_angle)
        names = [type(m).__name__ for m in dp.axes_metadata]
        mean_axes = tuple(i for i, nm in enumerate(names) if nm == "ScanAxis")
        dp = dp.mean(mean_axes).compute(progress_bar=False)
        arr = abtem_to_yx(dp.array)
        if arr.ndim == 2:
            arr = arr[None]
        thick = np.asarray(sub.exit_thicknesses, float)
        if len(thick) == arr.shape[0] - 1:                   # full potential: abTEM includes the entrance plane
            thick = np.concatenate([[0.0], thick])
        if thick[0] > 0:                                     # sliced potential: prepend the incident probe (t = 0)
            vac, _ = self.vacuum()
            xp = _xp(arr)
            arr = xp.concatenate([xp.asarray(vac)[None].astype(arr.dtype), arr], 0)
            thick = np.concatenate([[0.0], thick])
        return arr, thick, tuple(dp.angular_sampling[::-1])

    def cbeds_4d(self, tilt_y, tilt_x, thickness, scan):
        """Individual CBEDs at one thickness for an arbitrary abTEM scan, without averaging.

        Returns (array (n_scan_axis0, n_scan_axis1, ky, kx), sampling (dky, dkx)). abTEM orders the scan axes as
        (x, y) of the scan positions; callers that need PtyRAD's (y, x) raster order transpose the scan axes.
        """
        import abtem
        sm = self.sm
        pot = self._build_potential(self.atoms(), exit_planes=False)
        pot = pot.build().compute(progress_bar=False)[:self.n_slices_for(thickness)]
        probe = self.probe(tilt_y, tilt_x, pot)
        dp = probe.multislice(pot, scan=scan).diffraction_patterns(max_angle=self.max_angle).compute(progress_bar=False)
        return abtem_to_yx(dp.array), tuple(dp.angular_sampling[::-1])


def _xp(a):
    try:
        import cupy
        return cupy.get_array_module(a)
    except Exception:
        return np
