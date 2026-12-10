"""Probe extent at the bottom object slice: size, sideways walk from the tilted propagator, window rule."""
import importlib.util

import numpy as np
import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("pe", REPO / "scripts/analysis/ptyrad_probe_extent.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)

LAM, DX = 0.0196875, 0.150444


def test_defocused_probe_size_matches_geometric_optics():
    e = pe.extent(pe.probe({"C10": -20.0}, 30.0, LAM, DX), DX, LAM, depth_A=520.0)
    # the cone to 500 A from focus is 2 x 30 mrad x 500 A = 30 A wide; 90 % of a uniform disk: sqrt(0.9) of it
    assert e["size_A"] == pytest.approx(30.0 * np.sqrt(0.9), rel=0.06)
    assert np.allclose(e["centre_A"], 0, atol=0.2) and e["centred_A"] == pytest.approx(e["size_A"], abs=0.5)


def test_tilt_walks_the_probe_across_the_window():
    e = pe.extent(pe.probe({"C10": -20.0}, 30.0, LAM, DX), DX, LAM, depth_A=500.0, tilt_mrad=(-30.0, 10.0))
    assert np.abs(e["centre_A"]) == pytest.approx([15.0, 5.0], abs=0.2)
    assert e["centred_A"] > e["size_A"] + 20.0                   # twice the walk is added, less the tail of the disk


def test_window_rule_is_70_percent_in_64_px_steps():
    assert pe.window_px(26.9, DX) == 256                          # 26.9 / 0.7 = 38.4 A = 255.4 px
    assert pe.window_px(27.2, DX) == 320
    assert pe.window_px(5.0, DX) == 128


def test_a_reconstructed_probe_smaller_than_the_grid_is_padded_not_wrapped():
    small = pe.probe({"C10": -20.0}, 30.0, LAM, DX, n=192)
    a = pe.extent(small[None], DX, LAM, depth_A=500.0, tilt_mrad=(20.0, 0.0))
    b = pe.extent(pe.probe({"C10": -20.0}, 30.0, LAM, DX), DX, LAM, depth_A=500.0, tilt_mrad=(20.0, 0.0))
    assert a["centred_A"] == pytest.approx(b["centred_A"], rel=0.03)


def test_core_ignores_a_background_that_fills_the_window():
    p = pe.probe({"C10": -60.0}, 30.0, LAM, DX, n=384)[None]
    rng = np.random.default_rng(0)
    noise = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)
    noise *= np.sqrt(0.25 * (abs(p) ** 2).sum() / (abs(noise) ** 2).sum())
    clean = pe.extent(p, DX, LAM, 490.0)["size_A"]
    assert pe.extent(p + noise, DX, LAM, 490.0)["size_A"] > 1.5 * clean
    core, bg = pe.core(p + noise, DX, LAM)
    assert pe.extent(core, DX, LAM, 490.0)["size_A"] == pytest.approx(clean, rel=0.08)
    assert bg == pytest.approx(0.2, abs=0.03)                     # 0.25 / 1.25
