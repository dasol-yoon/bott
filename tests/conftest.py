from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs a GPU and/or minutes of runtime")


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.fixture(scope="session")
def repo():
    return REPO


def sim_cfg(cif, **over):
    """Minimal config dict for bott.simulation.Simulator (tests)."""
    from bott.config import DEFAULTS, deep_merge
    cfg = deep_merge(DEFAULTS, {"specimen": {"cif": str(cif)}})
    for k, v in over.items():
        sec, key = k.split("__", 1)
        cfg = deep_merge(cfg, {sec: {key: v}})
    return cfg
