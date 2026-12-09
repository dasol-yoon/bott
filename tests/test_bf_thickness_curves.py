"""Integrated BF intensity against thickness (scripts/synthetic/bf_thickness_curves.py), on a tiny CPU geometry."""
import importlib.util

import numpy as np

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("bft", REPO / "scripts/synthetic/bf_thickness_curves.py")
bft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bft)


def tiny(**kw):
    a = dict(t_max=12.0, sampling=0.15, extent=11.0, max_angle=40.0, device="cpu", step=1.5,
             det_shape=(40, 40), det_mrad_per_px=1.5, det_center=(20.0, 20.0), pattern_every=2)
    a.update(kw)
    return a


def test_vacuum_plane_holds_all_bf_intensity_and_configs_are_split_independently():
    tilts = [(0.0, 0.0), (-9.0, 4.0)]
    r = bft.simulate(REPO / "data/si/Si_110.cif", tilts, theta_deg=94.0, radii_mrad=(25.0, 30.0, 35.0),
                     configs=[None], **tiny())
    ibf = r["ibf"][0]                                   # (tilt, plane, radius)
    assert ibf.shape[0] == 2 and ibf.shape[2] == 3
    # entrance plane = the incident probe: everything inside 35 mrad, ~ all of it inside 30 (the aperture edge)
    assert np.allclose(ibf[:, 0, 2], 1.0, atol=2e-3)
    assert np.all(ibf[:, 0, 0] < ibf[:, 0, 1])
    assert np.all(r["total"][0][:, 1:] <= 1.0 + 1e-4)  # nothing created; some lost beyond max_angle
    assert r["thickness_A"][0] == 0.0 and r["thickness_A"][-1] <= 12.0 + 2.0
    assert r["patterns"].shape[1] == len(r["pattern_thickness_A"]) and r["patterns"].shape[-2:] == (40, 40)
    # phonon configurations are seeded by their index: running {0, 1} together equals running them separately
    both = bft.simulate(REPO / "data/si/Si_110.cif", tilts[:1], 94.0, (30.0,), configs=[0, 1], sigma_A=0.1, seed=7, **tiny())
    one = bft.simulate(REPO / "data/si/Si_110.cif", tilts[:1], 94.0, (30.0,), configs=[1], sigma_A=0.1, seed=7, **tiny())
    assert np.allclose(both["ibf"][1], one["ibf"][0], atol=1e-6)
    assert not np.allclose(both["ibf"][0], both["ibf"][1], atol=1e-6)
