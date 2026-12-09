"""Dask-free multislice for position-averaged CBED at every exit plane (``simulation.engine: cupy``).

Ported from quanpty's fast forward path (quanpty 0.4.0, ``quanpty.simulation.forward``: plan.py, window.py,
backends/xp.py), reduced to what BOTT needs: one probe, a unit-cell scan averaged into a PACBED, detection at every
exit plane, and an object tilt that changes on every call.

abTEM still builds every ingredient (potential, probe, Fresnel propagator with tilt, antialias aperture, detector
crop); only the hot loop runs here, in plain array code, without Dask:

    T_s = bandlimit(exp(i sigma V_s))                 once per potential (cached on the device)
    for each batch of probe positions:
        psi = ifft2(P(k) * scan phase ramp)
        for slice s: psi_k = fft2(psi * T_s) * propagator(tilt)
                     at an exit plane: accumulate |psi_k|^2 inside max_angle
                     psi = ifft2(psi_k)

The positions are summed as they go, so memory is one transmission stack plus a (n_exit, cx, cy) accumulator,
independent of the number of exit planes times positions that abTEM keeps until its final mean.

Window path (``simulation.window_px``, approximate): each probe propagates in an Np x Np window cut, with periodic
wrap-around, from the canvas transmission functions; the pattern is detected on the window's k-grid
(dk = 1 / (Np dx)). abTEM tilts the object by walking the beam sideways in every propagator, tan(tilt) dz per slice,
about 10 A over 600 A at 17 mrad; the window follows that walk in whole-pixel steps (an exact periodic roll of the
wave inside the window), so the beam stays centred whatever the tilt. Anything that leaves the window wraps around,
which is the approximation (probe tails, high-angle scattering through thick crystal).
"""
from __future__ import annotations

import numpy as np

from bott.conventions import abtem_to_yx

# complex elements per batch (quanpty: ~2M keeps cuFFT efficient without spilling the L2 cache much)
BATCH_ELEMENTS = 2 ** 21


def _to_numpy(a):
    if hasattr(a, "compute"):
        a = a.compute()
    return a.get() if hasattr(a, "get") else np.asarray(a)


def probe_fourier_modes(probe):
    """Fourier-space probe at the origin (M, nx, ny) complex64, unweighted-mean weights (M,) and the base tilt.

    Mirrors abTEM's ``Probe._calculate_array`` without the scan phase ramp, which has unit modulus and is applied
    per position by :class:`FastEngine` (as in quanpty.simulation.forward.plan._probe_fourier_modes).
    """
    from abtem.waves import Waves
    gpts = tuple(int(n) for n in probe.gpts)
    metadata = {k: v for k, v in probe.metadata.items() if not k.startswith("base_tilt")}
    w = Waves(np.ones(gpts, dtype=np.float32), energy=probe.energy, extent=probe.extent, metadata=metadata,
              reciprocal_space=True)
    w = probe.aberrations.apply(probe.tilt.apply(probe.aperture.apply(w))).normalize()
    arr = _to_numpy(w.array).astype(np.complex64)
    if arr.ndim == 2:
        return arr[None], np.ones(1, np.float32), tuple(w.base_tilt)
    if arr.ndim > 3:
        raise NotImplementedError("only one probe ensemble axis (a defocus spread) is supported")
    return arr, np.full(arr.shape[0], 1.0 / arr.shape[0], np.float32), tuple(w.base_tilt)


def crop_indices(gpts, crop_gpts):
    """Per-axis Fourier indices reproducing abTEM's ``fft_crop`` followed by ``fftshift``."""
    from abtem.core.fft import fft_crop
    out = []
    for n, m in zip(gpts, crop_gpts):
        enc = np.arange(n, dtype=np.float64).astype(np.complex128) + 1.0
        idx = np.rint(np.fft.fftshift(fft_crop(enc, new_shape=(m,))).real).astype(np.int64) - 1
        if np.any(idx < 0):
            raise ValueError("detector crop larger than the simulation grid")
        out.append(idx)
    return out


DETECT_FRAC = 0.4        # detection k-step at most this many detector pixels (1758: fitted blur within 2 % of the
                         # full canvas at 0.38, 10 % low at 0.76, 33 % low at 1.5; round 9)


def detect_pad_factor(dk_mrad, detector_mrad_per_px, frac=DETECT_FRAC):
    """Smallest zero-padding factor p with max(dk) / p <= frac * detector pixel (1 when the detector is unknown).

    The simulated pattern is resampled onto the detector grid and then blurred by the detector PSF (in detector
    pixels). The bilinear resampling is only an area integral when the simulation grid is finer than the detector
    pixel; on a coarser grid it is an extra blur, which a fitted PSF would absorb."""
    if detector_mrad_per_px is None:
        return 1
    dk = float(np.max(np.atleast_1d(dk_mrad)))
    return max(1, int(np.ceil(dk / (frac * float(detector_mrad_per_px)) - 1e-9)))


class FastEngine:
    """Position-averaged CBED stack of a :class:`bott.simulation.Simulator`, without abTEM's Dask multislice.

    Args:
        sim:        the Simulator (supplies the potential(s), probe, scan, max_angle, exit-plane spacing).
        window_px:  None = full canvas (exact, matches abTEM to float32 rounding); int = Np x Np probe window.
        batch:      probe positions per batch; None = ~2M complex elements per batch.
        cache:      keep the transmission functions on the device between calls ('auto': if they fit in 40 % of the
                    free memory; frozen-phonon configurations are otherwise rebuilt per call, ~0.1 s each).
    """

    def __init__(self, sim, window_px=None, batch=None, cache="auto"):
        from abtem.core.energy import energy2sigma, energy2wavelength
        self.sim = sim
        if sim.device == "gpu":
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        pot0 = sim._first_potential()
        self.canvas = tuple(int(n) for n in pot0.gpts)
        self.sampling = tuple(float(d) for d in pot0.sampling)
        self.energy = float(sim.sm["energy_eV"])
        self.wavelength = float(energy2wavelength(self.energy))
        self.sigma = np.float32(energy2sigma(self.energy))
        if window_px is None:
            self.window = None
        else:
            wp = np.atleast_1d(np.asarray(window_px, int)).ravel()
            self.window = (int(wp[0]), int(wp[-1]))
        if self.window is not None and any(w > n for w, n in zip(self.window, self.canvas)):
            raise ValueError(f"window {self.window} larger than the canvas {self.canvas}")
        self.gpts = self.window or self.canvas
        n_el = int(np.prod(self.gpts))
        self.batch = int(batch) if batch else max(1, BATCH_ELEMENTS // n_el)
        self.cache = cache
        self._T = {}
        self._probe = {}
        self._walk_sign = 1                                          # tests only: 0 / -1 disable / reverse the walk
        from abtem.antialias import antialias_aperture
        self.antialias_canvas = xp.asarray(antialias_aperture(self.canvas, self.sampling, np), dtype=xp.float32)
        self.antialias = xp.asarray(antialias_aperture(self.gpts, self.sampling, np), dtype=xp.float32)
        # detection: zero-pad the exit wave by pad (simulation.window_detect_pad) before the FFT, so the k-step is
        # 1/pad of this engine's (the same wave, sampled finer); then abTEM's diffraction_patterns(max_angle) crop
        # (parity 'odd') on that k-grid
        from abtem.waves import Waves
        dk = Waves(np.zeros(self.gpts, np.complex64), energy=self.energy, sampling=self.sampling).angular_sampling
        spec = sim.sm.get("window_detect_pad", "auto")
        self.pad = detect_pad_factor(dk, getattr(sim, "detector_mrad_per_px", None)) if spec == "auto" else int(spec)
        self.det_gpts = tuple(self.pad * g for g in self.gpts)
        ref = Waves(np.zeros(self.det_gpts, np.complex64), energy=self.energy, sampling=self.sampling)
        crop = ref._gpts_within_angle(sim.max_angle, parity="odd")
        cx, cy = crop_indices(self.det_gpts, crop)
        self.crop_ix, self.crop_iy = xp.asarray(cx), xp.asarray(cy)
        self.angular_sampling = tuple(float(a) for a in ref.angular_sampling)     # (x, y) mrad
        from abtem.core.grid import spatial_frequencies
        kx, ky = spatial_frequencies(self.gpts, (1.0, 1.0), xp=np)
        self.shift_kx = xp.asarray((-2 * np.pi * kx.astype(np.float32)).astype(np.float32))
        self.shift_ky = xp.asarray((-2 * np.pi * ky.astype(np.float32)).astype(np.float32))
        if self.window is not None:
            self._off = (xp.arange(self.window[0]), xp.arange(self.window[1]))

    # -- ingredients -----------------------------------------------------------------------------------------------
    def _use_cache(self, n_pots, n_slices):
        if self.cache != "auto":
            return bool(self.cache)
        need = n_pots * n_slices * np.prod(self.canvas) * 8
        if self.xp is np:
            return need < 2 ** 30
        free, _ = self.xp.cuda.runtime.memGetInfo()
        return need < 0.4 * (free + self.xp.get_default_memory_pool().free_bytes())

    def transmissions(self, i, pot):
        """Bandlimited transmission functions exp(i sigma V) of potential ``i``, all its slices (n, nx, ny)."""
        if i in self._T:
            return self._T[i]
        xp = self.xp
        V = pot.array
        V = V if isinstance(V, xp.ndarray) else xp.asarray(_to_numpy(V))
        T = xp.empty(V.shape, dtype=xp.complex64)
        for a in range(0, V.shape[0], 16):                          # bounded transient
            t = xp.exp(1j * (self.sigma * V[a:a + 16].astype(xp.float32))).astype(xp.complex64)
            T[a:a + 16] = xp.fft.ifft2(xp.fft.fft2(t) * self.antialias_canvas)
        pots = self.sim.potential()
        if self._use_cache(len(pots) if isinstance(pots, list) else 1, V.shape[0]):
            self._T[i] = T
        return T

    def probe(self, tilt_y, tilt_x):
        """(probe_k (M, nx, ny), weights (M,), propagator (nx, ny)) for an object tilt, on this engine's grid."""
        key = (round(float(tilt_y), 9), round(float(tilt_x), 9))
        if key in self._probe:
            return self._probe[key]
        from abtem.core.grid import Grid
        from abtem.multislice import _apply_tilt_to_fresnel_propagator_array, _fresnel_propagator_array
        xp = self.xp
        pot0 = self.sim._first_potential()
        p = self.sim.probe(tilt_y, tilt_x, pot0)
        if self.window is not None:                                  # 'native' window probe (quanpty default)
            p = p.copy()
            p._grid = Grid(extent=tuple(g * d for g, d in zip(self.window, self.sampling)), gpts=self.window)
        pk, w, base_tilt = probe_fourier_modes(p)
        dz = np.unique(np.round(np.asarray(pot0.slice_thickness, float), 9))
        if len(dz) != 1:
            raise NotImplementedError("slices of different thickness")
        prop = _fresnel_propagator_array(float(dz[0]), self.gpts, self.sampling, self.energy, "cpu")
        prop = prop * _to_numpy(self.antialias)
        if tuple(base_tilt) != (0.0, 0.0):
            prop = _apply_tilt_to_fresnel_propagator_array(prop, self.sampling, float(dz[0]), base_tilt)
        out = (xp.asarray(pk), xp.asarray(w), xp.asarray(np.asarray(prop, np.complex64)), tuple(base_tilt), float(dz[0]))
        if len(self._probe) > 64:
            self._probe.clear()
        self._probe[key] = out
        return out

    def positions(self):
        """Scan positions (N, 2) in A, abTEM (x, y) order."""
        return np.asarray(self.sim.scan().get_positions(), np.float64).reshape(-1, 2)

    # -- forward pass ----------------------------------------------------------------------------------------------
    def _detect(self, psi_k, w):
        sub = psi_k[..., self.crop_ix[:, None], self.crop_iy[None, :]]
        return ((sub.real ** 2 + sub.imag ** 2) * w[None, :, None, None]).sum((0, 1))

    def _detect_real(self, psi, w):
        """Detected intensity of real-space waves (B, M, nx, ny), zero-padded to det_gpts before the FFT (pad > 1),
        in chunks so the padded array stays within the batch's memory."""
        xp = self.xp
        if self.pad == 1:
            return self._detect(xp.fft.fft2(psi), w)
        nx, ny = self.gpts
        rows = max(1, psi.shape[0] // self.pad ** 2)
        out = None
        for a in range(0, psi.shape[0], rows):
            c = psi[a:a + rows]
            buf = xp.zeros(c.shape[:2] + self.det_gpts, xp.complex64)
            buf[..., :nx, :ny] = c
            d = self._detect(xp.fft.fft2(buf), w)
            out = d if out is None else out + d
        return out

    def _initial(self, pk, pos):
        xp = self.xp
        p = (pos / np.asarray(self.sampling)).astype(np.float32)
        origin = None
        if self.window is not None:
            half = np.asarray([g // 2 for g in self.window], np.int64)
            origin = np.rint(p).astype(np.int64) - half
            p = (p - origin).astype(np.float32)
        p = xp.asarray(p)
        ex = xp.exp(1j * (self.shift_kx[None, :] * p[:, 0:1])).astype(xp.complex64)
        ey = xp.exp(1j * (self.shift_ky[None, :] * p[:, 1:2])).astype(xp.complex64)
        psi = xp.fft.ifft2((ex[:, :, None] * ey[:, None, :])[:, None] * pk[None]).astype(xp.complex64)
        return psi, origin

    def _window_index(self, origin):
        xp = self.xp
        nx, ny = self.canvas
        o = xp.asarray(origin)
        ix = (o[:, 0:1] + self._off[0][None]) % nx
        iy = (o[:, 1:2] + self._off[1][None]) % ny
        return (ix[:, :, None] * ny + iy[:, None, :])[:, None]           # (B, 1, Np, Np) flat canvas indices

    def _stack_one(self, T, n, exits, pk, w, prop, walk):
        """Summed detected intensity (len(exits) + 1, cx, cy) over all positions for one transmission stack."""
        xp = self.xp
        pos = self.positions()
        acc = xp.zeros((len(exits) + 1, len(self.crop_ix), len(self.crop_iy)), xp.float32)
        is_exit = np.zeros(n, bool)
        is_exit[exits] = True
        slot = np.cumsum(is_exit)                                         # accumulator row after slice s
        for a in range(0, len(pos), self.batch):
            psi, origin = self._initial(pk, pos[a:a + self.batch])
            acc[0] += self._detect_real(psi, w)
            shift = np.zeros(2, np.int64)
            for s in range(n):
                if origin is None:
                    t = T[s]
                else:
                    step = walk[s] - shift                                # follow the tilted beam (whole pixels)
                    if step.any():
                        psi = xp.roll(psi, tuple(int(-v) for v in step), axis=(-2, -1))
                        shift = walk[s].copy()
                    t = T[s].reshape(-1)[self._window_index(origin + shift)]
                psi_k = xp.fft.fft2(psi * t) * prop
                if s < n - 1 or (is_exit[s] and self.pad > 1):
                    psi = xp.fft.ifft2(psi_k)
                if is_exit[s]:
                    acc[slot[s]] += self._detect(psi_k, w) if self.pad == 1 else self._detect_real(psi, w)
        return acc / len(pos)

    def stack(self, tilt_y, tilt_x, n_slices):
        """PACBED at the entrance plane and after every ``sim.every``-th of the first ``n_slices`` slices.

        Returns (array (n_exit + 1, ky, kx) on the device, thickness_A (n_exit + 1,), angular sampling (ky, kx) mrad),
        the same layout as the abTEM path of :meth:`bott.simulation.Simulator.stack`.
        """
        pots = self.sim.potential()
        pots = pots if isinstance(pots, list) else [pots]
        pk, w, prop, base_tilt, dz = self.probe(tilt_y, tilt_x)
        every = self.sim.every
        exits = np.arange(every - 1, n_slices, every)
        # beam walk of the tilted propagator, in pixels, after slice s: s * dz * tan(tilt) / dx (exp(-2 pi i k a)
        # moves a wave by +a); the window follows it in whole pixels
        walk = None
        if self.window is not None:
            d = self._walk_sign * np.array([np.tan(base_tilt[i] * 1e-3) * dz / self.sampling[i] for i in range(2)])
            walk = np.rint(np.arange(n_slices)[:, None] * d[None, :]).astype(np.int64)
        acc = None
        for i, pot in enumerate(pots):
            T = self.transmissions(i, pot)
            a = self._stack_one(T, n_slices, exits, pk, w, prop, walk)
            acc = a if acc is None else acc + a
        acc = acc / len(pots)
        thick = np.concatenate([[0.0], (exits + 1) * dz])
        return abtem_to_yx(acc), thick, self.angular_sampling[::-1]

    def vacuum(self):
        """The untilted incident probe's pattern on this engine's grid (thickness 0)."""
        xp = self.xp
        pk, w, _, _, _ = self.probe(0.0, 0.0)
        psi, _ = self._initial(pk, np.zeros((1, 2)) + np.asarray(self.gpts) * np.asarray(self.sampling) / 2)
        return abtem_to_yx(self._detect_real(psi, w)), self.angular_sampling[::-1]
