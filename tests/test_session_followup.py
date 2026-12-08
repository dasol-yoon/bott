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
