# Changelog

All notable changes to this project will be documented in this file.

## 2026.12.11 round 10 (branch chl-dev-s10-ptyrad): PtyRAD on the 20 thin datasets
- `scripts/survey/make_ptyrad_r10.py`: one params file per dataset (50 nm, 1 nm slices, BOTT tilt, fast-acbf probe);
  `--rerun` (wider window) and `--refine` (5 A slices or padded box, half learning rates).
- `scripts/survey/ptyrad_pad_checkpoint.py`: empty slices on top of a checkpoint, the probe moved back with the tilted
  propagator. `scripts/analysis/ptyrad_probe_extent.py`: size of the beam core against the window.
- Readout (`scripts/analysis/ptyrad_r10_readout.py`): the lean from lattice phases (rounds 7-8 read about a tenth of it), and
  the thickness at half of the crystal's median brightness. Half of the peak read 1820 and 1822 25-30 % thin.
- `ptyrad_r10_contact.py`, `ptyrad_r10_trust.py`, `ptyrad_r10_summary.py` (figures, table data),
  `ptyrad_z_recenter_check.py` (obj_z_recenter moves the probe without the tilt).
- Result: thickness within 21 % of BOTT and lean below 3 mrad on 19 of 20 (not 1744). The y lean follows
  (BF/DF start - BOTT) on the ten seeded datasets, r = 0.97. Report: `docs/reports/2026-12-11-bott-round10-report/`.

## 2026.12.09 round 9 (branch chl-dev-s9-expfit): the round-8 initialisation in BOTT, re-fit, sensitivity, phonons
- `bott/initial_guess.py`: I_BF thickness inversion on shipped frozen-phonon curves, the window rule (64 px steps of
  0.75 t_max, floor 192 px, was 128), the BF/DF seed decision and the loss-screened candidates (each logged with its
  loss and time).
- Pipeline: `bo.tilt_init: bfdf` (seed / screen / wide fallback), `bo.thickness_init: ibf`, `simulation.window_px:
  auto`, `bo.polish_exact` (one full-canvas thickness profile at the optimum). Round-7 behaviour stays the default.
  Session generator and CLI print the inits.
- Detector blur (decision R9-1): `ForwardModel.sigma_detector` (the PSF in detector px, fitted on the full canvas)
  and `sigma_window` (the window engine's own k-blur); the run meta records both. Detection padding and a single blur
  sigma were implemented, benchmarked worse and reverted (`scripts/synthetic/bench_detect_pad.py`,
  `scripts/analysis/plot_detector_psf.py`). Test: `tests/test_detector_psf.py`.
- PACBED sensitivity study (`scripts/synthetic/pacbed_sensitivity.py`, `scripts/analysis/sensitivity_figs.py`):
  the position-averaged PACBED is invariant to C10, C12, C21, C23 (< 1e-6); tilt-thickness coupling grows with t.
- Survey: `scripts/survey/round9_table.py` (start, result, distance, evaluations to converge, change from round 7),
  `scripts/analysis/plot_round9_starts.py`.
- Frozen phonons on the experimental data: `scripts/synthetic/thickness_profile_phonons.py`,
  `phonon_tilt_grid.py`, `phonon_branch_compare.py` (thin vs thick branch on the same configurations).
- Beam-intensity thickness check: `scripts/synthetic/pacbed_stack.py` (uncropped PACBEDs against thickness),
  `transmitted_fraction_curves.py`; `scripts/analysis/transmitted_fraction.py`, `transmitted_fraction_compare.py`,
  `plot_transmitted_fraction.py`, `plot_square_fraction.py`. `bf_thickness_curves.py` gains `every_n_slices`.
- PLAN.md: round-9 findings; round 10 = PtyRAD on the 20 thin datasets; round 11 not planned yet; the rest in a backlog.
- Report: `docs/reports/2026-12-09-bott-round9-report/`.

## 2026.12.09 round 8 (branch chl-dev-s8-init): initial guesses and efficient settings
- `bott/zone_axis.py`: zone-axis estimators from the experimental pattern alone. `bf_dip` finds the TDS absorption
  minimum inside the BF disk (pattern / vacuum, 5 px grey closing, normalised Gaussian). `df_twofold` finds the 2-fold
  centre of the dark field (TDS Kikuchi bands). `df_lines` (radial line voting) is kept but weak.
- `bott/laue.py`: `symmetry_significance` (S sqrt(N_overlap / 2)). `min_overlap` and `norm` options for
  `zone_axis_position` / `estimate_tilt`; the round-7 behaviour is the default.
- Tilt-init rule, validated on frozen-phonon PACBEDs of known tilt. Seed when `bf_dip` and `df_twofold` agree to 3 mrad:
  24/24 right in simulation, 19/29 datasets seeded and all within 3.3 mrad of BOTT. Otherwise screen the candidates
  by the windowed loss (`scripts/bench/candidate_screen.py`). Not yet a `bo.tilt_init` mode (round 9).
- Thickness from I_BF(28 mrad)/vacuum against frozen-phonon curves (`scripts/synthetic/bf_thickness_curves.py`,
  `scripts/analysis/plot_bf_thickness.py`): 56 A rms against BOTT with one session offset, leave-one-out.
- Window mode bench (`scripts/bench/window_session.py`, `plot_window_bench.py`): the window must grow with
  thickness, ~0.75 px per A of t_max at dx 0.10 A (256 px exact to ~340 A, 9x).
- The paraxial tilted propagator is accurate to 50 mrad (`scripts/synthetic/paraxial_tilt_error.py`).
- tcBF C10 recovery on simulated 4D-STEM of known defocus (`sim_4dstem.py`, `run_tcbf_c10_series.sh`,
  `tcbf_c10_curves.py`, `plot_tcbf_c10.py`): mid-plane C10 to 9 A at 100 A; comb ambiguity of +-50-110 A at 250 A.
- PtyRAD round-8 params (`scripts/survey/make_ptyrad_r8.py`): depth 1.2 t + 50 A, tcBF C10 at the box entrance,
  probe window from the probe spread, batch x grad_accumulation = 128 sized to the GPU. Comparison:
  `scripts/analysis/ptyrad_r8_compare.py`.
- Analysis: `session_za_overlay.py`, `session_init_estimators.py`, `validate_tilt_estimators.py`,
  `za_spot_contrast.py`, `session_bf_intensity.py`; benches `tilt_line_loss.py`, `static_vs_phonon_tilt.py`.
- `bf_dip` returns the dip magnitude as `info["dip"]` (was `info["depth"]`, ambiguous next to object depth); the
  scripts and JSON outputs follow.
- Figures: `za_dip_rows.py` (exp / sim / difference for chosen datasets: is the dip visible in the experiment alone),
  `ptyrad_r8_contact.py` (depth-summed phase, round 7 against the round-8 variants).
- PLAN.md: the four core questions, reviewed every round. Rounds revised: 9 = refine and redo BOTT on the experimental
  data plus an exploratory PACBED sensitivity study (tilt, thickness, C10, C12, C21, C23); 10 = PtyRAD fine-tuning;
  11 = simulation evaluation, arbitration (question 4) and the thickness gap.
- Report: `docs/reports/2026-12-09-bott-round8-report/`.

## 2026.12.08 round 7 (branch chl-dev-s7-fastsim)
- `simulation.engine: cupy` (`bott/fastsim.py`): Dask-free multislice in the quanpty style. Transmission functions
  are built once; detection reads the exit planes in Fourier space. It matches abTEM to rel. 1e-4, is 13x faster at
  600 A and uses 5.6x less memory (Si 1758 geometry, RTX 5000 Ada). `simulation.window_px` adds a tilt-following
  probe window (exact when it covers the canvas; 512 px: +3.9 % loss, 1.5x faster).
- `bo.tilt_init: none | laue | symmetry | auto`, with `tilt_init_halfwidth_mrad` and `tilt_init_fallback_mrad`:
  - the zone-axis centre of the uncropped PACBED narrows the tilt bounds and seeds BO (`bott/laue.py`);
  - `auto` uses the 2-fold symmetry centre, gated on z, the distance from the search boundary and the prominence
    over the runner-up;
  - the sign is fixed by frozen-phonon simulations and by the BO fits of Si 1758 and 1804-1808.
- BF-disk edge fit: steepest radial fall-off with 3-MAD residual rejection. The half-maximum fit followed bright
  bands outside the disk in strongly tilted patterns (R 30 -> 40 px, centre 10 px off).
- `ExpData.full_pattern` / `full_center_px` hold the uncropped pattern.
- Benchmark `scripts/bench/simulator_si.py`; validation `scripts/calibrate/laue_validation.py` and
  `scripts/analysis/session_zone_axis.py`; schematic `scripts/analysis/laue_schematic.py`.
- Survey tooling: `scripts/slurm/bott_pool.sub` work-pool worker (atomic `mkdir` claim; `POOL_CONDA` /
  `POOL_PREFIX` reuse it for PtyRAD). `session_followup.py summary` merges several passes, keeping the lowest loss
  per set and skipping unfinished runs. `ptyrad` sizes the object depth to the BOTT thickness (`--layers-auto`),
  reads the scan step from each file and skips sets coarser than 1 A (`--max-step-A`).
- Quality-check figures `scripts/analysis/session_pacbed_fits.py` (exp / sim / residual per set) and
  `ptyrad_session_sections.py` (depth sum, xz / yz sections, lean, FWHM, theta004).
- Session 2026-09-09 surveyed in three passes (base; wide tilt for datasets that stopped at +-17 mrad; t <= 1000 A
  for six thick datasets). 1841, 1842 and 1844 were scanned at 4 A over 607 A, not 0.5 A: renamed `*_step4A.hdf5`
  on altas and excluded (`bott.experiment.scan_step_A`, `--max-step-A` in both generators). Test set: the 29
  datasets at 0.5 A, all reconstructed with PtyRAD at the BOTT tilt.
- `make_session_configs.py`: tilt bounds and fallback default to +-50 mrad (abTEM's ~1 degree paraxial warning is
  not a cap).
- Schematic of the 2-fold symmetry estimate, `scripts/analysis/symmetry_schematic.py`. Round 8 (initial guesses, analysis methods) and round 9 (re-runs) plans in `PLAN.md`.

## 2026.12.08 (chl-dev refactor, branches chl-dev-s0 ... chl-dev-s6)
- One convention everywhere (quanpty / PtyRAD): `(ky, kx)` patterns, PtyRAD object tilt `(tilt_y, tilt_x)`,
  theta > 0 counter-clockwise as displayed. `docs/conventions.md`; exact legacy mapping `legacy_to_new`.
- YAML configs with `extends:`, `--set` overrides and explicit paths (`bott/config.py`); CLI `bott-run run|check`.
- Experiment loading from raw 4D HDF5 / TIFF / NPY (`bott/experiment.py`): dead pixels, BF-disk calibration, the
  pattern's own disk centre by an edge fit, cropping without resampling.
- Simulator (`bott/simulation.py`): potential built once and cached; every exit plane from one multislice; unit-cell
  scan on a lattice-commensurate grid (exact crystal symmetry); frozen phonons as an explicit configuration loop.
- Detector (`bott/detector.py`): rotation, cropping and resampling in one area-weighted interpolation; Gaussian
  blur none | sigma_px | auto (fitted to the vacuum).
- Forward model (`bott/forward.py`): detector-frame `(t, tilt, theta)` -> experimental grid, interpolation between
  exit planes, intensity modes.
- In-plane rotation theta as an optional BO parameter; rotation order from the CIF via spglib (`bott/symmetry.py`).
- BO loop (`bott/bo.py`) independent of the physics, named parameters, checkpoint/resume, `thickness_mode: profile`;
  reproduces the legacy EI / EICF proposals.
- Defaults: `bo.algo: TS`, `bo.thickness_mode: profile` (benchmark in the 2026-12-08 report); was EICF / direct.
- Probe-current drift: `experiment.dose` interpolates the vacuum counts in time between vacuum references (cold FEG).
- Robust (Theil-Sen) slice-lean tilt readout of PtyRAD reconstructions (`scripts/calibrate/mep_reference.py`).
- SLURM scripts pin OMP/MKL/OpenBLAS/numba threads to the allocated CPUs (altas does not bind jobs to cores).
- Session survey generator (`scripts/survey/make_session_configs.py`).
- Data and figures: quanpty synthetic PACBED, BOTT 4D data for a PtyRAD round trip, loss landscapes, convention
  figure, convergence plots (`scripts/`). Legacy notebooks and runners archived (`archive/`).

## 2025.04.17
- Fix the incorrect `train_Y = pixelLoss` assignment for EI so it's fitting a GP model with maximization direction
- Improve printing with best value, best params, etc.

## 2025.04.16
- Add `norm_arr` option to `OptimizationProblem` so we can disble the max normalization. Feel like we should first figure out whether the total intensity of PACBED changes significantly with thickness in simulation.

## 2025.04.15
- Clean up temporary notebooks
- Add support of Apple Silicon (MPS) GPU to `print_system_info`
- Add individual device, dtype assignment for botorch and physics simulation
- Add explicit timing for each major part including GP model fitting, acquisition function sampling, and physics simulation

## 2025.04.13
- Fix the "EICF" algo by allowing objective lamda to take `X=None` becuase it's strictly needed for botorch 0.13.0
- Worked through the `device` for major components but seems like BO runs slower on GPU with botorch (see `runner.ipynb`)
- Add `environment.yml`; Update `README.md` for installation instruction.

## 2025.04.12
- @PB hook up the `optimization.py` and `runner.ipynb`
- Pull `abtem_device` out of `params_abtem` dict so we can specify it outside, default currently set as "cpu". Also rename the `abTEM` into `abtem` for simplicity.
- Add `reduce` option to loss functions so we can optionally keep the first (batch) dimension
- Specify `dtype` and `device` for `problem.py` so we can easily switch between CPU/GPU and data type.
- Modify `reduction.py` so all tiling functions are supporting (B,H,W) 3D input tensors. (B,H,W) -> (B, mxn, H/m, W/n)
- Polish `optimization.py` to make consistent tensor construction with device/dtype, use batch processing, improve comments

## 2025.04.10
- Add `figure_full_abTEM_simulation_timing` and `figure_potential_generation_timing` notebooks
- Initiate the notebook for GD and AD-based multislice development

## 2025.04.09
- Refine `reduction` module. Generalize the vert/hori tiling into `get_long_tiles`. Rename `domainKnowledgeTile` into `circular_tiles` for clarity. Enable overlapping tiles by specifying "tile_width" and allowing padding the measurement. Enable different reduce methods including "mean", "sum", and "False/None" to return the original tiles for debugging purpose.
- Modify `OptimizationProblem` so it can correctly initialized with the `super().__init__()`.
- Change the `ground_truth_path` to `ground_truth` for more flexibility
- Implictly assume input `X` is a size 1 tensor of (3,), but we can decide whether we want it that way or not, just needs to be consistent.
- Shuffle the order of fields for output file name so it's "Thickness_0200_TiltX_15_TiltY_16.tif" just like the order for `simulate_cbed`

## 2025.04.08
- Rename modules into `physics_models` and `problem`
- Add `run_bott.ipynb` notebook for temporarily development
- Add `CHANGELOG.md` to log the changes and archive todos/ideas
- Add `.gitignore` to allow keeping some large files untracked by Git
- Modify `__init_.py` by commenting out all import and add a `__version__` variable
- Refactor the `simulate_cbed` function and make it cpu/gpu compatible
- Split `metrics` module into `loss` and `reduction` for clarity
- Add `simulate_potential` in case we're doing GD in the future
- Fill in `loss` and `reduction` modules

# Note
- I ended up choosing to use "measurement" for diffraction patterns, "y" for the reduced diffraction (so it's cleaner in the `loss`), and "loss" for the loss output. From the surrogate model end we will just call it "objective". Like surrogate_model.get_objective(), and def get_objective() return loss.

# TODO
- `loss` might need some discussion of whether we need to return a list or not
- Need to make sure we have the correct normalization and resampling for both the measurement_true and measurement_simu

# Package architecture as of 2025.04.08
- __ init __  : keeps the version
- io            : all the loading/saving related operations, expected to be very minimal
- loss          : the LossFunction class
- optimization  : contains wrapper function for the optimization task (run trial, get new sample)
- physics_models: variants of physical forward model like f(thickness, tilt) = PACBED. Could change into a class if we have more physics model in the future
- problem       : core class that combines physics model, tiling, loss into a test function. problem.evaluate() = objective
- reduction     : the ReductionFunction class for preprocessing needed before calculating loss (tiling in our case)
- utils         : everything that fall out of other modules
- visualization : everything about plotting 

The workflow would be calling the wrapper function in `optimization`, which calls the `problem` class. The `problem` class would have the needed components (physics model, reduction function, loss function) initiated and return the objective value so the wrapper function (`run_one_trial`) can complete 1 trial.

Hopefully we can make `optimization` and `problem` to be entirely task-agnostic, and let it focus only on x, y, and objective. So that they can work on something beyond PACBED calibration. `physics_models` currently considers only f(thickness, tilt) = PACBED, but we can freely add more physics models to include other target parameters or different type of forward process.

When we are about to add "gradient descent" or "classical BO" or other optimization strategy, they would probably get into `optimization` module. A cleaner solution is to make a `OptimizationTask` class, and implement the specific routine for strategies like "gradient descent", "classical BO", "composite BO".