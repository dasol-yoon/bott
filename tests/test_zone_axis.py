"""bott.zone_axis: BF-dip estimator on synthetic patterns of known zone axis."""
import numpy as np

from bott.zone_axis import bf_dip


def disk_pattern(dip_rc, shape=(80, 80), center=(39.6, 40.3), R=29.0, depth=0.15, width=6.0, lines=True, seed=0):
    rr, cc = np.indices(shape)
    r = np.hypot(rr - center[0], cc - center[1])
    vac = 1.0 / (1.0 + np.exp((r - R) / 0.7))
    p = vac * (1.0 - depth * np.exp(-((rr - center[0] - dip_rc[0]) ** 2 + (cc - center[1] - dip_rc[1]) ** 2)
                                  / (2 * width ** 2)))
    if lines:                                   # sharp Bragg deficit lines crossing the disk, not through the dip
        for a, off in ((0.3, -12.0), (2.0, 9.0), (-1.1, 4.0)):
            d = (rr - center[0]) * np.cos(a) + (cc - center[1]) * np.sin(a) - off
            p *= 1.0 - 0.3 * np.exp(-d ** 2 / (2 * 0.8 ** 2))
    rng = np.random.default_rng(seed)
    p = rng.poisson(p * 2000) / 2000
    return p, vac, center, R


def test_dip_found_inside_the_disk_despite_bragg_lines_and_noise():
    for dip in [(0.0, 0.0), (-11.0, 6.0), (15.0, -14.0)]:
        p, v, c, R = disk_pattern(dip)
        pos, info = bf_dip(p, v, c, R)
        assert np.hypot(*(pos - np.array(dip))) < 2.5, (dip, pos)     # px ~ mrad; the BO window is +-6
        assert info["z"] > 3 and info["depth"] > 0.05


def test_flat_disk_has_no_significant_dip():
    p, v, c, R = disk_pattern((0.0, 0.0), depth=0.0, lines=False)
    _, info = bf_dip(p, v, c, R)
    assert info["depth"] < 0.03
