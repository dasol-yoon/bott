"""simulation.engine: cupy (bott/fastsim.py) against the abTEM path on a small Si [110] geometry."""
import numpy as np
import pytest

from bott.config import load_config
from tests.conftest import REPO, gpu_available

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not gpu_available(), reason="needs a GPU")]

OVR = ["simulation.thickness.max_A=60", "specimen.extent_A=[24,24]", "experiment.preprocess.crop=[48,48]",
       "bo.params.thickness_A=[10,60]", "simulation.scan.step_A=0.6"]


def sim(*extra):
    from bott.simulation import Simulator
    cfg = load_config(REPO / "configs/si_1758.yaml", OVR + list(extra))
    return Simulator(cfg, max_angle_mrad=40.0)


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def on_grid(st, step=1.0, half=36.0):
    """A stack resampled onto a common angular grid (mrad), each plane normalised to unit sum."""
    from scipy.ndimage import map_coordinates
    a = st.numpy()
    g = np.arange(-half, half + 1e-9, step)
    out = []
    for p in a:
        r = g[:, None] / st.sampling_mrad[0] + (p.shape[0] - 1) / 2
        q = g[None, :] / st.sampling_mrad[1] + (p.shape[1] - 1) / 2
        v = map_coordinates(p, [np.broadcast_to(r, (len(g), len(g))), np.broadcast_to(q, (len(g), len(g)))], order=1)
        out.append(v / v.sum())
    return np.array(out)


@pytest.fixture(scope="module")
def ref():
    s = sim()
    return {k: s.stack(*k, t_stop=60).numpy() for k in [(0.0, 0.0), (1.5, -2.5)]}, s


@pytest.mark.parametrize("tilt", [(0.0, 0.0), (1.5, -2.5)])
def test_cupy_exact_matches_abtem_at_every_exit_plane(ref, tilt):
    r, s0 = ref
    s = sim("simulation.engine=cupy")
    st = s.stack(*tilt, t_stop=60)
    a = st.numpy()
    assert a.shape == r[tilt].shape
    np.testing.assert_allclose(st.thickness_A, s0.stack(*tilt, t_stop=60).thickness_A, atol=1e-6)
    assert st.sampling_mrad == pytest.approx(s0.stack(*tilt, t_stop=60).sampling_mrad)
    assert rel(a, r[tilt]) < 1e-4


def test_cupy_every_second_plane_and_vacuum(ref):
    r, s0 = ref
    s = sim("simulation.engine=cupy", "simulation.thickness.every_n_slices=2")
    st = s.stack(1.5, -2.5, t_stop=60)
    full = r[(1.5, -2.5)]
    assert rel(st.numpy(), full[::2][: len(st.thickness_A)]) < 1e-4
    v, samp = s.vacuum()
    v0, _ = s0.vacuum()
    assert rel(np.asarray(v.get() if hasattr(v, "get") else v), np.asarray(v0.get() if hasattr(v0, "get") else v0)) < 1e-4


def test_window_equal_to_canvas_is_exact_even_with_tilt(ref):
    r, s0 = ref
    s = sim("simulation.engine=cupy")
    nx, ny = s._first_potential().gpts
    sw = sim("simulation.engine=cupy", f"simulation.window_px=[{nx},{ny}]")
    assert rel(sw.stack(1.5, -2.5, t_stop=60).numpy(), r[(1.5, -2.5)]) < 1e-4


def test_window_follows_the_tilted_beam():
    """abTEM tilts by walking the beam tan(tilt) dz per slice; the window must follow in that direction. Through 200 A
    at 15 mrad (3 A walk in a 9.6 A window) following it must beat walking the other way, and not lose to standing
    still. (Most of the window error here is its coarse k-grid, dk = 1/9.6 A, not the walk.)"""
    O = ["simulation.thickness.max_A=200", "specimen.extent_A=[30,30]", "bo.params.thickness_A=[10,200]"]
    exact = on_grid(sim("simulation.engine=cupy", *O).stack(15.0, 0.0, t_stop=200), step=2.0)[-1]
    errs = {}
    for sign in (1, 0, -1):
        s = sim("simulation.engine=cupy", "simulation.window_px=96", *O)
        s.fast_engine()._walk_sign = sign
        errs[sign] = float(np.abs(on_grid(s.stack(15.0, 0.0, t_stop=200), step=2.0)[-1] - exact).sum()) / 2
    print("misplaced fraction at 200 A, walk sign +1 / 0 / -1:", errs)
    assert errs[1] < errs[-1] and errs[1] <= errs[0] * 1.01


def test_engine_validation():
    from bott.config import ConfigError
    with pytest.raises(ConfigError, match="simulation.engine"):
        load_config(REPO / "configs/si_1758.yaml", OVR + ["simulation.engine=torch"])
    with pytest.raises(ConfigError, match="window_px"):
        load_config(REPO / "configs/si_1758.yaml", OVR + ["simulation.window_px=64"])   # needs engine cupy
