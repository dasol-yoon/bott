"""bott.initial_guess: round-8 initialisation rules (thickness from I_BF, window rule, BF/DF seed, candidate screen)."""
import numpy as np
import pytest

from bott import initial_guess as ig
from tests.conftest import REPO

TABLE = REPO / "data/si/ibf_curves_si110_300kV_30mrad.npz"


# -- thickness from the integrated BF intensity -------------------------------------------------------------------

def test_ibf_ratio_is_relative_to_the_vacuum_within_the_same_radius():
    rr, cc = np.indices((81, 81))
    vac = (np.hypot(rr - 40, cc - 40) <= 30).astype(float)          # 1 mrad/px, all intensity within 30 mrad
    pat = 0.9 * np.roll(vac, 1, axis=0)                              # 10 % lost, disk 1 px off: its own centre
    assert ig.ibf_ratio(pat, (41, 40), 1.0, vac, (40, 40), r_mrad=28) == pytest.approx(0.9)
    assert ig.ibf_ratio(pat, (41, 40), 1.0, vac, (40, 40), dose_scale=0.9, r_mrad=28) == pytest.approx(1.0)
    # same quantity as the simulated curves: I_BF(r, t) / I_BF(r, incident probe), not over the vacuum's total
    assert ig.ibf_ratio(vac, (40, 40), 1.0, vac, (40, 40), r_mrad=15) == pytest.approx(1.0)


def test_thickness_from_ibf_inverts_the_table_and_applies_the_offset():
    cur = ig.IBFCurves.load(TABLE)
    for mag, t_true in ((0.0, 300.0), (12.0, 500.0), (22.0, 800.0)):
        I = cur.at(t_true, mag)
        assert ig.thickness_from_ibf(I, mag, cur) == pytest.approx(t_true, abs=3.0)
        # a session offset delta = I_sim - I_exp: the experiment reads lower, the calibrated inversion undoes it
        assert ig.thickness_from_ibf(I - 0.019, mag, cur, offset=0.019) == pytest.approx(t_true, abs=3.0)
    assert np.isnan(ig.thickness_from_ibf(0.2, 5.0, cur))           # never reached inside the table


def test_thickness_bounds_from_tilt_candidates_are_conservative():
    cur = ig.IBFCurves.load(TABLE)
    I = cur.at(400.0, 5.0)
    lo, hi, info = ig.thickness_bounds(I, [5.0, 20.0], cur, offset=0.0, lo_factor=0.6, hi_factor=1.6)
    t5, t20 = ig.thickness_from_ibf(I, 5.0, cur), ig.thickness_from_ibf(I, 20.0, cur)
    assert t20 < t5                                                 # the curve falls faster at larger tilt
    assert lo == pytest.approx(0.6 * t20) and hi == pytest.approx(1.6 * t5)
    assert info["estimates_A"] == pytest.approx([t5, t20])


# -- window rule --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("t_max, expected", [(300, 256), (340, 256), (500, 384), (1000, 768), (60, 192), (200, 192), (260, 256)])
def test_window_rule_matches_the_round8_bench(t_max, expected):
    # round 8 at dx 0.10 A, 30 mrad: 256 px exact to ~340 A, 384 px to ~510 A (0.75 px per A of t_max)
    assert ig.window_px(t_max, dx_A=0.10, semiangle_mrad=30.0) == expected


def test_window_rule_scales_with_sampling():
    assert ig.window_px(500, dx_A=0.05, semiangle_mrad=30.0) == 768


# -- tilt: BF & DF seed, else the candidate screen ----------------------------------------------------------------

def test_seed_when_bf_and_df_agree():
    d = ig.tilt_decision({"bf_dip": (10.0, 2.0), "df_twofold": (11.5, 3.0), "twofold": (-30.0, 5.0)}, agree_mrad=3.0)
    assert d["mode"] == "seed"
    assert d["tilt"] == pytest.approx((10.75, 2.5))


def test_screen_when_bf_and_df_disagree_with_distinct_candidates():
    d = ig.tilt_decision({"bf_dip": (10.0, 2.0), "df_twofold": (20.0, 3.0), "twofold": (10.5, 2.5),
                          "twofold_z": (40.0, 0.0)}, agree_mrad=3.0, dedupe_mrad=2.0)
    assert d["mode"] == "screen"
    names = [c["name"] for c in d["candidates"]]
    assert names == ["bf_dip", "df_twofold", "twofold_z"]           # twofold is within 2 mrad of bf_dip: dropped


def test_screen_picks_the_candidate_whose_grid_reaches_the_lowest_loss():
    truth = np.array([12.3, -4.1])
    loss = lambda ty, tx: float(np.hypot(ty - truth[0], tx - truth[1]))       # a single basin at the truth
    cands = [{"name": "a", "tilt": (30.0, 0.0)}, {"name": "b", "tilt": (13.0, -3.0)}, {"name": "c", "tilt": (0.0, 0.0)}]
    res = ig.screen(cands, loss, half_mrad=3.0, n=7)
    assert res["best"]["name"] == "b"
    assert np.hypot(*(np.array(res["best"]["tilt"]) - truth)) < 0.6           # grid step 1 mrad
    assert res["n_evaluations"] == 3 * 49
    assert [c["name"] for c in res["candidates"]] == ["a", "b", "c"]
