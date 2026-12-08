"""Rotation symmetry of the specimen about the beam axis (z), used to bound the in-plane rotation theta.

Only proper rotations about z with no z-translation are counted: those map the slab, entrance surface included,
onto itself, so the PACBED (averaged over probe positions, which absorbs any in-plane translation) is invariant
under them. Screw axes along z (e.g. hcp 6_3) are not counted: they relate the crystal to itself shifted along the
beam, which leaves the pattern invariant only for an infinitely thick crystal.
"""
from __future__ import annotations

import warnings

import numpy as np
import spglib


def rotation_order(atoms, symprec=1e-3) -> int:
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    L = np.asarray(atoms.cell[:]).T                                   # columns = lattice vectors (Cartesian)
    if not np.allclose(L[2, :2], 0, atol=1e-6):
        raise ValueError("rotation_order expects a cell with a and b in the xy plane (c spans the beam axis z)")
    z = np.array([0.0, 0.0, 1.0])
    best = 1
    for R, t in zip(sym["rotations"], sym["translations"]):
        Rc = L @ R @ np.linalg.inv(L)
        if np.linalg.det(Rc) < 0 or not np.allclose(Rc @ z, z, atol=1e-6):
            continue
        cz = (L @ t)[2] / L[2, 2]                                     # z-translation / c period
        if min(cz % 1, 1 - cz % 1) > 1e-4:
            continue
        ang = np.degrees(np.arctan2(Rc[1, 0], Rc[0, 0])) % 360
        if ang < 1e-6:
            continue
        best = max(best, int(round(360 / min(ang, 360 - ang))))
    if best == 1:
        warnings.warn("no rotation about the beam axis found (or the structure is P1): rotation order = 1, "
                      "theta is periodic in 360 deg", UserWarning, stacklevel=2)
    return best


def theta_period_deg(atoms, order="auto") -> float:
    n = rotation_order(atoms) if order == "auto" else int(order)
    return 360.0 / n
