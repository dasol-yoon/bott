"""PtyRAD follow-up generator: object depth sized to the BOTT thickness."""
import importlib.util

import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("session_followup", REPO / "scripts/survey/session_followup.py")
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


@pytest.mark.parametrize("t, n", [(107.5, 30), (222.7, 30), (357.1, 43), (599.1, 72), (900.0, 72)])
def test_n_layers_covers_the_bott_thickness_with_margin(t, n):
    assert sf.n_layers(t, slice_A=10.0, margin=1.2, lo=30, hi=72) == n


def test_merge_keeps_the_lowest_loss_pass_per_set_and_records_it():
    rows = [{"name": "s1816", "loss": 3.1, "at_bound": ["tilt_y_mrad"], "pass": "base"},
            {"name": "s1816", "loss": 0.79, "at_bound": [], "pass": "wide"},
            {"name": "s1758", "loss": 0.60, "at_bound": [], "pass": "base"}]
    m = {r["name"]: r for r in sf.merge_rows(rows)}
    assert m["s1816"]["pass"] == "wide" and m["s1816"]["loss"] == 0.79
    assert m["s1816"]["other_passes"] == [{"pass": "base", "loss": 3.1, "at_bound": ["tilt_y_mrad"]}]
    assert m["s1758"]["pass"] == "base" and m["s1758"]["other_passes"] == []
    assert [r["name"] for r in sf.merge_rows(rows)] == ["s1758", "s1816"]


def test_collect_passes_skips_runs_still_in_progress(monkeypatch, tmp_path):
    done = {"name": "s1901", "loss": 1.48, "at_bound": [], "finished": True}
    running = {"name": "s1905", "loss": 1.30, "at_bound": [], "finished": False}
    monkeypatch.setattr(sf, "collect", lambda d, trial=1: [dict(done), dict(running)])
    rows = sf.collect_passes([str(tmp_path / "thick")], 0)
    assert [r["name"] for r in rows] == ["s1901"] and rows[0]["pass"] == "thick"
