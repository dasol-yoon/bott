"""Rotation order about the beam axis (z), from the CIF via spglib."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from bott.symmetry import rotation_order, theta_period_deg
from tests.conftest import REPO


def test_si110_is_twofold():
    from bott.simulation import read_cell
    assert rotation_order(read_cell(REPO / "data/si/Si_110.cif")) == 2


def test_srtio3_001_is_fourfold():
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                cell=[3.905] * 3, pbc=True)
    assert rotation_order(sto) == 4


def test_hexagonal_c_axis_is_sixfold():
    assert rotation_order(bulk("Mg", "hcp", a=3.21, c=5.21)) in (3, 6)   # hcp has a 6_3 screw: pure rotations give 3
    assert rotation_order(bulk("Mg", "hcp", a=3.21, c=5.21)) == 3


def test_p1_falls_back_to_one_with_warning():
    rng = np.random.default_rng(0)
    a = Atoms("H4", scaled_positions=rng.random((4, 3)), cell=[3.1, 4.3, 5.7], pbc=True)
    with pytest.warns(UserWarning, match="no rotation"):
        assert rotation_order(a) == 1


def test_theta_period_from_config():
    from bott.simulation import read_cell
    cell = read_cell(REPO / "data/si/Si_110.cif")
    assert theta_period_deg(cell, "auto") == 180.0
    assert theta_period_deg(cell, 1) == 360.0
