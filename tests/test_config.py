import numpy as np
import pytest
import yaml

from bott.config import ConfigError, config_hash, load_config


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "data"; d.mkdir()
    np.save(d / "p.npy", np.ones((8, 8))); np.save(d / "v.npy", np.ones((8, 8)))
    (d / "x.cif").write_text("dummy")
    cfgdir = tmp_path / "configs"; cfgdir.mkdir()
    (cfgdir / "_base.yaml").write_text(yaml.safe_dump({
        "specimen": {"cif": "../data/x.cif"}, "output": {"dir": "~/bott-out"}, "bo": {"n_init": 5}}))
    (cfgdir / "run.yaml").write_text(yaml.safe_dump({
        "extends": "_base.yaml", "experiment": {"pattern": "../data/p.npy", "vacuum": {"path": "../data/v.npy"}},
        "bo": {"algo": "EI"}}))
    return tmp_path


def test_extends_merge_and_relative_paths(files):
    cfg = load_config(files / "configs/run.yaml")
    assert cfg["experiment"]["pattern"] == {"path": str(files / "data/p.npy"), "key": None}
    assert cfg["experiment"]["vacuum"]["path"] == str(files / "data/v.npy")
    assert cfg["specimen"]["cif"] == str(files / "data/x.cif")       # resolved against _base.yaml's folder
    assert cfg["output"]["dir"].endswith("bott-out") and not cfg["output"]["dir"].startswith("~")
    assert cfg["bo"]["n_init"] == 5 and cfg["bo"]["algo"] == "EI" and cfg["bo"]["max_iter"] == 50
    assert cfg["name"] == "run"


def test_overrides_and_hash(files):
    a = load_config(files / "configs/run.yaml")
    b = load_config(files / "configs/run.yaml", ["bo.algo=TS", "bo.params.inplane_rotation_deg=[80, 110]"])
    assert b["bo"]["algo"] == "TS" and b["bo"]["params"]["inplane_rotation_deg"] == [80, 110]
    assert config_hash(a) == config_hash(b)                                  # BO settings do not change the hash
    c = load_config(files / "configs/run.yaml", ["simulation.lateral_sampling_A=0.1"])
    assert config_hash(a) != config_hash(c)


@pytest.mark.parametrize("ov,msg", [
    ("bo.algo=XX", "bo.algo"), ("bo.params.tilt_x_mrad=[5, -5]", "lo < hi"),
    ("postprocess.detector_blur=3", "detector_blur"), ("bo.params.thickness_A=[10, 900]", "max_A"),
    ("experiment.preprocess.flip=diag", "flip"), ("specimen.cif=/no/such.cif", "not found"),
])
def test_validation_errors(files, ov, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(files / "configs/run.yaml", [ov])


def test_absolute_path_kept(files):
    cfg = load_config(files / "configs/run.yaml", [f"experiment.pattern={files}/data/p.npy"])
    assert cfg["experiment"]["pattern"]["path"] == f"{files}/data/p.npy"
