"""YAML configuration: defaults, ``extends:`` inheritance, explicit paths, ``--set`` overrides, validation.

Paths are never looked up through environment variables. A path in a config file is absolute, or relative to the
directory of the file that declares it; ``~`` is expanded. ``resolved`` configs (written next to every result)
contain absolute paths only.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
from pathlib import Path

import yaml

DEFAULTS = {
    "name": None,
    "experiment": {
        "pattern": None,                   # {path, key} or a path string; .tif/.tiff/.npy/.hdf5/.h5
        "vacuum": None,                    # same form; needed for bf_disk calibration and vacuum_calibrated intensity
        # Probe-current drift (cold FEG): null, or {time: "HH:MM" of the pattern, references: [{time, path, key}, ...]}.
        # The vacuum counts used by vacuum_calibrated intensity are then interpolated in time between the references
        # (constant outside their range); `vacuum` still supplies the disk shape (calibration, blur, centre).
        "dose": None,
        "preprocess": {
            "flip": "none",                # none | ud | lr | transpose | rot180 | antitranspose
            "dead_pixels": {"method": "none", "threshold": 10.0},
            "center": "auto",              # auto (edge fit of the pattern's own BF disk) | vacuum | [row, col]
            "crop": None,                  # null | [rows, cols] around the centre
        },
    },
    "calibration": {
        "convergence_angle_mrad": 30.0,
        "sampling": {"method": "bf_disk", "threshold": 0.5, "robust": True, "mrad_per_px": None},
        "inplane_rotation_deg": 0.0,       # theta0 > 0 = crystal turned counter-clockwise as displayed
    },
    "specimen": {
        "cif": None,
        "extent_A": [76.0, 76.0],          # lateral supercell size (rounded up to whole cells)
        "rotation_symmetry_order": "auto", # auto (spglib, about the beam axis z) | int
        "frozen_phonons": {"enabled": False, "n_configs": 8, "sigmas": None, "seed": 42},
    },
    "simulation": {
        "energy_eV": 300e3,
        "semiangle_mrad": 30.0,
        "defocus_A": 0.0,
        "aberrations": {},
        "lateral_sampling_A": 0.115,
        "grid": "commensurate",            # commensurate (whole pixels per unit cell, exact lattice symmetry) | sampling
        "slice_thickness_A": "auto",       # auto = CIF c / (number of distinct atomic layers along z)
        "parametrization": "lobato",
        "projection": "finite",
        "max_angle_mrad": "auto",          # auto = experimental half-diagonal + 2 px
        "scan": {"mode": "unit_cells", "cells": [1, 1], "step_A": 0.3, "start_A": None, "end_A": None},
        "thickness": {"max_A": 500.0, "every_n_slices": 1},
        "device": "gpu",
        # abtem = abTEM's Dask multislice (reference); cupy = bott/fastsim.py, the same physics without Dask, summing
        # positions as it goes (matches abTEM to float32 rounding, several times faster, far less memory)
        "engine": "abtem",
        # cupy only: null = full canvas (exact) | Np (Np x Np) | [Nx, Ny] window | auto = the round-8 rule, wide enough
        # for the probe spread to t_max (bott.initial_guess.window_px; the full canvas when it would not be smaller)
        "window_px": None,
        # cupy: zero-pad each detected exit wave by this factor before its FFT (the same wave, sampled finer in k), so
        # the k-step is well below the detector pixel and the detector blur stays a detector property. auto = the
        # smallest factor reaching 0.4 detector px (bott.fastsim.detect_pad_factor); 1 = off
        "window_detect_pad": "auto",
    },
    "postprocess": {
        "resample": {"oversample": 8},
        "detector_blur": "none",           # none | {sigma_px: float} | auto (fit to the vacuum reference)
        "intensity": {"mode": "vacuum_calibrated", "scale": 1000.0},   # vacuum_calibrated | sum | raw
    },
    "bo": {
        "params": {"thickness_A": [10.0, 500.0], "tilt_y_mrad": [-10.0, 10.0], "tilt_x_mrad": [-10.0, 10.0],
                   "inplane_rotation_deg": None},
        "algo": "TS",
        "n_init": 7,
        "max_iter": 50,
        "manual_init": [],
        # Initial tilt from the PACBED's zone-axis centre: none | laue (concentric arcs; unstable on real data) |
        # symmetry (2-fold centre) | auto (= symmetry, with the fallback below when the gate fails) | bfdf (round 8,
        # bott/initial_guess.py: BF-dip and DF 2-fold agree -> seed; else screen the candidates by the loss; a screened
        # loss above tilt_init_screen.max_loss -> fallback). The tilt bounds become estimate +- tilt_init_halfwidth_mrad
        # (inside bo.params); the estimate is the first point.
        "tilt_init": "none",
        "tilt_init_halfwidth_mrad": 4.0,
        "tilt_init_fallback_mrad": None,   # no trusted estimate: null = keep bo.params | v = tilt bounds +-v (inside them)
        "tilt_init_agree_mrad": 3.0,       # bfdf: BF and DF estimates closer than this seed the BO
        "tilt_init_screen": {"half_mrad": 3.0, "n": 5, "max_loss": None},   # bfdf: grid per candidate; null = trust any
        # Thickness range from the experimental pattern: none (bo.params.thickness_A) | ibf (integrated BF intensity over
        # the vacuum, inverted on frozen-phonon curves at the tilt estimate; the range is [lo_factor x, hi_factor x]
        # the estimate, inside bo.params, and simulation.thickness.max_A follows its top)
        "thickness_init": "none",
        "thickness_init_ibf": {"path": None, "radius_mrad": 28.0, "offset": 0.0, "lo_factor": 0.6, "hi_factor": 1.6},
        "polish_exact": True,              # with a simulator window: the final thickness profile on the full canvas
        "trial": 0,
        "thickness_mode": "profile",        # direct | profile (thickness from the exit-plane stack, Stage 5b)
        "reduction": {"type": "square", "num_tiles": 3},
        "tile_scale": "auto",              # auto = sqrt(pixels of each tile) | float | list
        "loss": {"type": "SSE", "dp_pow": 1.0},
        "eicf": {"eps_base": 10.0, "eps_c": 1.5, "mc_samples": 512},
        "gp": {"fixed_noise": 1e-6},
        "device": "cpu",
    },
    "output": {"dir": None, "save_patterns": False, "cache": True},
}

PATH_KEYS = [("experiment", "pattern"), ("experiment", "vacuum"), ("specimen", "cif"), ("output", "dir"),
             ("bo", "thickness_init_ibf")]
ENUMS = {
    ("experiment", "preprocess", "flip"): {"none", "ud", "lr", "transpose", "rot180", "antitranspose"},
    ("calibration", "sampling", "method"): {"bf_disk", "fixed"},
    ("simulation", "scan", "mode"): {"unit_cells", "window"},
    ("postprocess", "intensity", "mode"): {"vacuum_calibrated", "sum", "raw"},
    ("bo", "algo"): {"EI", "KG", "TS", "Random", "EICF"},
    ("bo", "thickness_mode"): {"direct", "profile"},
    ("bo", "reduction", "type"): {"square", "domain", "domain8quad", "circular", "long"},
    ("simulation", "device"): {"gpu", "cpu"},
    ("simulation", "grid"): {"commensurate", "sampling"},
}
SIM_SECTIONS = ("experiment", "calibration", "specimen", "simulation", "postprocess")


class ConfigError(ValueError):
    pass


def deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(p, root: Path) -> str:
    q = Path(str(p)).expanduser()
    return str(q if q.is_absolute() else (root / q).resolve())


def _resolve_paths(d: dict, root: Path) -> dict:
    d = copy.deepcopy(d)
    for sec, key in PATH_KEYS:
        v = (d.get(sec) or {}).get(key)
        if v is None:
            continue
        if isinstance(v, dict):
            if v.get("path") is not None:
                v["path"] = _resolve(v["path"], root)
        else:
            d[sec][key] = _resolve(v, root)
    dose = (d.get("experiment") or {}).get("dose")
    if isinstance(dose, dict):
        for r in dose.get("references") or []:
            if isinstance(r, dict) and r.get("path") is not None:
                r["path"] = _resolve(r["path"], root)
    return d


def _load_file(path: Path, seen=()) -> dict:
    path = Path(path).expanduser().resolve()
    if path in seen:
        raise ConfigError(f"circular 'extends' at {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    raw = _resolve_paths(raw, path.parent)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return deep_merge(_load_file(path.parent / parent, seen + (path,)), raw)


def parse_override(s: str):
    if "=" not in s:
        raise ConfigError(f"override '{s}' is not key=value")
    k, v = s.split("=", 1)
    node = {}
    cur = node
    keys = k.strip().split(".")
    for kk in keys[:-1]:
        cur[kk] = {}
        cur = cur[kk]
    cur[keys[-1]] = yaml.safe_load(v)
    return node


def _get(d, keys):
    for k in keys:
        d = d[k]
    return d


def _validate_dose(cfg):
    d = cfg["experiment"].get("dose")
    if d is None:
        return
    if not isinstance(d, dict) or d.get("time") is None or not d.get("references"):
        raise ConfigError("experiment.dose needs time and a non-empty list of references [{time, path, key}]")
    if cfg["experiment"]["vacuum"] is None:
        raise ConfigError("experiment.dose needs experiment.vacuum (the shape reference)")
    for r in d["references"]:
        if not isinstance(r, dict) or r.get("time") is None or r.get("path") is None:
            raise ConfigError(f"experiment.dose.references entries need time and path, got {r!r}")
        if not Path(r["path"]).exists():
            raise ConfigError(f"experiment.dose.references: file not found: {r['path']}")


def validate(cfg: dict) -> dict:
    _validate_dose(cfg)
    for keys, allowed in ENUMS.items():
        v = _get(cfg, keys)
        if v not in allowed:
            raise ConfigError(f"{'.'.join(keys)} = {v!r}; allowed: {sorted(allowed)}")
    for name, rng in cfg["bo"]["params"].items():
        if rng is None:
            continue
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and rng[0] < rng[1]):
            raise ConfigError(f"bo.params.{name} must be null or [lo, hi] with lo < hi, got {rng!r}")
    for k in ("thickness_A", "tilt_y_mrad", "tilt_x_mrad"):
        if cfg["bo"]["params"][k] is None:
            raise ConfigError(f"bo.params.{k} is required")
    b = cfg["bo"]
    if b["tilt_init"] not in ("none", "laue", "symmetry", "auto", "bfdf"):
        raise ConfigError(f"bo.tilt_init must be none, laue, symmetry, auto or bfdf, got {b['tilt_init']!r}")
    sc = b["tilt_init_screen"]
    if not (int(sc["n"]) >= 2 and float(sc["half_mrad"]) > 0):
        raise ConfigError(f"bo.tilt_init_screen needs n >= 2 and half_mrad > 0, got {sc!r}")
    if b["thickness_init"] not in ("none", "ibf"):
        raise ConfigError(f"bo.thickness_init must be none or ibf, got {b['thickness_init']!r}")
    if b["thickness_init"] == "ibf":
        p = b["thickness_init_ibf"].get("path")
        if p is None or not Path(p).exists():
            raise ConfigError(f"bo.thickness_init = ibf needs bo.thickness_init_ibf.path (an existing curve table), got {p!r}")
    sm = cfg["simulation"]
    if sm["engine"] not in ("abtem", "cupy"):
        raise ConfigError(f"simulation.engine must be abtem or cupy, got {sm['engine']!r}")
    if sm["window_px"] is not None and (sm["engine"] != "cupy" or
                                        (sm["window_px"] != "auto" and min(np.atleast_1d(sm["window_px"])) < 16)):
        raise ConfigError("simulation.window_px needs simulation.engine: cupy and at least 16 px (or auto)")
    dp = sm.get("window_detect_pad", "auto")
    if not (dp == "auto" or (isinstance(dp, (int, np.integer)) and not isinstance(dp, bool) and dp >= 1)):
        raise ConfigError(f"simulation.window_detect_pad must be auto or an integer >= 1, got {dp!r}")
    if cfg["bo"]["params"]["thickness_A"][1] > cfg["simulation"]["thickness"]["max_A"]:
        raise ConfigError("bo.params.thickness_A upper bound exceeds simulation.thickness.max_A")
    blur = cfg["postprocess"]["detector_blur"]
    if not (blur in ("none", "auto", None) or (isinstance(blur, dict) and "sigma_px" in blur)):
        raise ConfigError(f"postprocess.detector_blur must be none, auto or {{sigma_px: float}}, got {blur!r}")
    if cfg["experiment"]["pattern"] is None:
        raise ConfigError("experiment.pattern is required")
    if cfg["specimen"]["cif"] is None:
        raise ConfigError("specimen.cif is required")
    if cfg["output"]["dir"] is None:
        raise ConfigError("output.dir is required (absolute, or relative to the config file)")
    for sec, key in PATH_KEYS[:3]:
        v = cfg[sec][key]
        if v is None:
            continue
        p = v["path"] if isinstance(v, dict) else v
        if not Path(p).exists():
            raise ConfigError(f"{sec}.{key}: file not found: {p}")
    s = cfg["calibration"]["sampling"]
    if s["method"] == "fixed" and not s.get("mrad_per_px"):
        raise ConfigError("calibration.sampling.method = fixed needs mrad_per_px")
    if s["method"] == "bf_disk" and cfg["experiment"]["vacuum"] is None:
        raise ConfigError("calibration.sampling.method = bf_disk needs experiment.vacuum")
    if cfg["postprocess"]["intensity"]["mode"] == "vacuum_calibrated" and cfg["experiment"]["vacuum"] is None:
        raise ConfigError("postprocess.intensity.mode = vacuum_calibrated needs experiment.vacuum")
    if cfg["postprocess"]["detector_blur"] == "auto" and cfg["experiment"]["vacuum"] is None:
        raise ConfigError("postprocess.detector_blur = auto needs experiment.vacuum")
    return cfg


def load_config(path, overrides=(), check=True) -> dict:
    cfg = deep_merge(DEFAULTS, _load_file(Path(path)))
    cwd = Path.cwd()
    for o in overrides:
        cfg = deep_merge(cfg, _resolve_paths(parse_override(o), cwd))
    if cfg["name"] is None:
        cfg["name"] = Path(path).stem
    for key in ("pattern", "vacuum"):
        v = cfg["experiment"][key]
        if isinstance(v, str):
            cfg["experiment"][key] = {"path": v, "key": None}
    return validate(cfg) if check else cfg


def config_hash(cfg: dict, sections=SIM_SECTIONS, n=10) -> str:
    blob = json.dumps({s: cfg[s] for s in sections}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:n]


def dump_config(cfg: dict, path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
