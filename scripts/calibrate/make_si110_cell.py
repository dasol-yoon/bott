"""Write data/si/Si_110.cif: periodic orthorhombic Si cell for the [110] zone axis.

x // [001] (a), y // [1-10] (a/sqrt2), z // [110] (a/sqrt2, the beam). 4 atoms; two atomic layers along z, 1.92 A apart.
Replaces data/si/legacy/one_layer_Si_110_77A.cif (2.20 A seam in x, 3 % low density).
Usage: python scripts/calibrate/make_si110_cell.py [a_A=5.431] [out=data/si/Si_110.cif]
"""
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk


def si110(a=5.431):
    cub = bulk("Si", "diamond", a=a, cubic=True)
    basis = np.stack([[0, 0, 1.0], np.array([1, -1, 0]) / np.sqrt(2), np.array([1, 1, 0]) / np.sqrt(2)], 1)
    L = np.array([a, a / np.sqrt(2), a / np.sqrt(2)])
    big = cub * (3, 3, 3)
    p = (big.positions - a) @ basis
    frac = p / L
    keep = np.all((frac > -1e-6) & (frac < 1 - 1e-6), axis=1)
    pos = np.mod(p[keep], L)
    pos[np.isclose(pos, L)] = 0.0
    return Atoms("Si" * int(keep.sum()), positions=pos, cell=L, pbc=True)


if __name__ == "__main__":
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 5.431
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "data/si/Si_110.cif"
    cell = si110(a)
    cell.write(out)
    print(f"wrote {out}: {len(cell)} atoms, cell {np.round(cell.cell.lengths(), 4)} A")
