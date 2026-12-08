# BOTT (Bayesian Optimized Tilt & Thickness)

Use Bayesian Optimization to get thickness and tilt of the given position averaged convergent beam electron diffraction (PACBED) image. 

This package uses abTEM to simulate PACBEDs, which are used as input images during the Bayesian Optimization.

## Getting started
1. Install [miniforge](https://github.com/conda-forge/miniforge), then create the environment and install the package:

```bash
conda env create -f environment.yml
conda activate bott
pip install -e .
```

The environment pins torch 2.5.1 (CUDA 12.4 wheels), botorch 0.13, abTEM 1.0.12 and cupy. `cuda-nvcc` provides libNVVM
for abTEM's GPU kernels. Your NVIDIA driver must support CUDA 12.4 or newer (`nvidia-smi`).

2. Run the tests with `pytest`. The GPU golden tests are marked `slow`; run them with `pytest -m slow`.

## Usage

BOTT fits the thickness, the crystal tilt and (optionally) the in-plane rotation of a specimen to a PACBED, given a
CIF and a YAML config. Every path is explicit in the config (absolute, or relative to the file that declares it).

```bash
bott-run check --config configs/si_1758.yaml                     # resolve, validate, print calibration and grid
bott-run run   --config configs/si_1758.yaml --set bo.algo=EI --trials 0-2
bott-run run   --config configs/si_1758.yaml --set bo.thickness_mode=profile --set bo.params.inplane_rotation_deg=[83,103]
```

Results go to `<output.dir>/<name>/<config hash>/<algo>[_profile]/trial_<n>.pt`, next to the resolved config
(`trial_<n>.config.yaml`). Runs resume from their checkpoint.

* `configs/_base.yaml`: shared settings for the 300 kV / 30 mrad Si data; every key is documented in
  `bott/config.py:DEFAULTS`.
* `configs/si_1758.yaml`: the experimental Si [110] data, read directly from the raw 4D HDF5 files.
  `configs/si_1758_phonons.yaml` adds frozen phonons.
* `configs/synthetic_si_quanpty.yaml`: a quanpty-simulated PACBED with known parameters.
* `configs/altas/`: the same configs with cluster paths; `scripts/slurm/bott_array.sub` runs a job list.

**Conventions.** Patterns are `(ky, kx)` arrays; tilts are PtyRAD object tilts `(tilt_y, tilt_x)` in the detector
frame; theta > 0 turns the crystal counter-clockwise as displayed. The results can go straight into PtyRAD
(`tilt_params: init_tilts`). See `docs/conventions.md`.

**Parameters.** `bo.params` gives a `[lo, hi]` range, or `null` to fix the parameter. A fixed theta is
`calibration.inplane_rotation_deg`. With `bo.thickness_mode: profile`, the thickness leaves the BO: every
evaluation simulates all exit planes and keeps the best one.

**Analysis scripts** (`scripts/analysis/`): `landscape.py` / `plot_landscape.py` (loss over tilt at every
thickness), `compare_patterns.py` (experiment vs simulation), `plot_convergence.py`, `convention_figure.py`.
**Data generation** (`scripts/synthetic/`): `make_quanpty_pacbed.py` (synthetic PACBED via quanpty),
`make_bott_4d.py` (BOTT 4D data and PtyRAD params for a ptychographic round trip).
**Calibration** (`scripts/calibrate/`): `mep_reference.py` (tilt, theta and thickness of a PtyRAD reconstruction),
`make_si110_cell.py`, `make_ptyrad_fixed_tilt.py`.

## Support
If you run into problems, have questions or suggested features / modifications, please create an issue [here](https://github.com/dasol-yoon/bott/issues/new/choose).

## Authors
- Dasol Yoon (dy327@cornell.edu)
- Poompol Buathong (pb482@cornell.edu)
- Chia-Hao Lee (cl2696@cornell.edu)

## License

## Citation
