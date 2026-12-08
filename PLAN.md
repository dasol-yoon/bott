# BOTT clean-up and refactor plan

Status: **draft for review** (2026-12-08). Branch: `chl-dev` (from `resize-sim` @ a270b95).
Evidence for every "broken / stale / works" statement below is in
`docs/reports/2026-12-08-bott-codebase-review.html` (execution results of every runner and notebook).

## Goals

1. A repo where every tracked file is either package code, a config, a script, data with provenance, docs, or
   explicitly archived. No loose files at the root.
2. Reproducible runs: one entry point driven by a YAML config. Results carry the resolved config. No notebooks
   outside `archive/`.
3. A forward model whose geometry is explicit and tested: calibration, in-plane rotation, tilt frame, resampling,
   detector blur and intensity scaling. Everything is expressed in the **experimental pattern's frame**.
4. Thickness handled through abTEM exit planes, with "feed all thicknesses to BO" available as an opt-in upgrade.

## Ground rules

- One stage = one branch off the previous stage (`chl-dev/s0-baseline`, `chl-dev/s1-cleanup`, ...). Commit in logical
  units. Nothing is merged into `chl-dev` or pushed without explicit approval.
- Tests first (pytest), then implementation. Run the full suite at the end of every stage and report pass/fail counts.
- Behaviour-changing fixes are config switches whose **default reproduces the current behaviour** until a benchmark
  justifies flipping the default. Each flip is recorded with its numbers in `CHANGELOG.md`.
- Benchmark data and outputs live under `~/scratch/bott-bench/`, never on network mounts.
- Coordinate deletions with Dasol and Poompol. Several runners and `.sub` files encode their cluster workflows.

---

## Stage 0: Safety net (no behaviour change)

Purpose: freeze today's numerical behaviour so later stages can show they did not change it by accident.

- [ ] `tests/` with fast unit tests (CPU, < 1 min total):
  - `resample_to_angular_grid`: total-intensity conservation, centring convention ((M-1)/2 vs n//2), identity
    when sampling and shape match.
  - `measure_bf_disk_radius`: synthetic disks of known radius with blur, noise and a hot pixel (the hot-pixel case is
    expected to fail today: mark it `xfail` and link it to Stage 3).
  - `reduction` (square/domain tiles: shapes, remainder handling), `loss.SSE` shapes, `optimization.solve` (ε clamp
    and identity pixel = ε·patch + δ).
- [ ] Golden regression set (GPU, marked `@pytest.mark.slow`), generated from the current code and stored as `.npz`
      under `tests/golden/` (small: 80² and 112² patterns):
  - `simulate_cbed` for code_A and code_B params at 3 fixed (t, tx, ty).
  - The first 3 BO proposals of code_A EICF with a fixed seed and `n_init=3`.
- [ ] Baseline benchmark (`scripts/bench/bench_forward.py`): wall time and peak GPU memory per simulation for code_A,
      code_B, code_Bph, STO38, GaO, HFO. Today's numbers (RTX 5000 Ada): about 13 s Si-A, 43 s GaO (full 48.6 Å
      supercell scan).

Acceptance: `pytest` green (with the known xfails), golden files committed, baseline table in the stage report.

## Stage 1: Clean-up and layout (no behaviour change)

### 1a. Remove

| What | Why (verified 2026-12-08) |
|---|---|
| `.DS_Store`, `bott/._physics_models.py`, `bott/._problem.py`, `bott/._reduction.py` | macOS metadata; add `.DS_Store` and `._*` to `.gitignore` |
| `runner_file/STO28_runner.py`, `STO28.sub`, `submit-loop-STO28.sh` | executed: `TypeError: run_one_trial() got an unexpected keyword argument 'eps_bound'` |
| `scripts/domain.py`, `scripts/run.sub` | executed: same `eps_bound` TypeError |
| `submit.sub` | calls `runner_file/runner.py`, which does not exist |
| `simulated_notfix.sub`, `STO38_notfix.sub` | differ only in SLURM partition and exclude lists |
| `bott/bott/__init__.py` (sys.path shim) | only needed by `scripts/run.sub`; replaced by `pip install -e .` |
| `todos.txt` | both items superseded; fold into CHANGELOG or issues |
| `data/cropped_exp_pacbed_mag-2.tiff`, `data/gammaGa2O3_edited.cif` | unreferenced (confirm with the team first) |

Untracked clutter in the main checkout (`bott/__pycache__`, the 2025 `results/` with a dir named `('EI',)`) is
local only: delete by hand.

### 1b. Move notebooks to `archive/` with an inventory

Policy: no notebooks outside `archive/`. Analysis that is still needed becomes a script (Stage 2).

| Notebook | Executed result | Destination |
|---|---|---|
| `runner.ipynb` | current API works (`run_one_trial` loop ran); scratchpad with a bare `break` cell and a pasted `sbatch` line | archive |
| `plot.ipynb` | reads current checkpoints, but hard-codes `n_init=2` and 50 evals → `IndexError` on current runs | archive; rewrite as `scripts/analysis/plot_convergence.py` |
| `test.ipynb` | runs on current checkpoints (needs the results path) | archive (superseded by the convergence script) |
| `scripts/20250901-plot_domain.ipynb`, `…_square_3plots.ipynb` | API-compatible; need a `./imgs/th*_tx*_ty*.tif` library not in the repo | archive; landscape plotting becomes `scripts/analysis/landscape.py` |
| `scripts/figure_*_timing.ipynb`, `scripts/simu_abtem.ipynb`, `scripts/gradient_descent_and_pytorch_multislice.ipynb` | run once `H:\workspace\bott` is replaced (see report) | archive; timing becomes `scripts/bench/` |
| `archive/*.ipynb` (12) | 8 fail on `botorch.fit.fit_gpytorch_model` (removed); others on `metrics` module, undefined `load`, abTEM <1.0 `storage=`, Mac-only paths | stay; strip outputs (62 MB → small) |

- Rename to `archive/notebooks/YYYY-MM-DD_<topic>.ipynb`. Write `archive/README.md` with columns: new name, old path,
  last commit (date, author), purpose, last known working env, why archived.
- Strip outputs with `nbstripout` (history keeps the originals; the tip gets light).

### 1c. Target layout

```
bott/                 package (modules listed in Stage 3)
configs/              YAML configs (Stage 2)
scripts/
  run_bo.py           single entry point (Stage 2)
  runners/            today's runner_file/*.py, moved with git mv; deleted once configs reach parity
  slurm/              submit.sub (generic) + sweep.sh
  calibrate/          BF-disk and rotation calibration (Stages 3-4)
  analysis/           convergence, landscapes, figures
  bench/              forward-model and BO benchmarks
data/                 + data/README.md: provenance of every file (raw vs processed, how produced)
tests/
docs/reports/
archive/              + archive/README.md
README.md  CHANGELOG.md  PLAN.md  pyproject.toml  environment.yml
```

- [ ] `git mv runner_file/* scripts/runners/`, and `*.sub` / `submit-loop-*.sh` into `scripts/slurm/` (kept until Stage 2).
- [ ] `pyproject.toml` (setuptools, `pip install -e .`); remove `sys.path` hacks from runners.
- [ ] `environment.yml` ← the verified `environment.local.yml` (adds `cuda-nvcc` for abTEM's numba kernels; drops the
      deprecated `pytorch` channel pin). Fix README (it references non-existent `environment_bott_general.yml` and
      `scripts/run_bott.ipynb`).

Acceptance: root contains only the files above. Golden tests pass unchanged. A grep for removed paths (`runner_file/`,
`bott/bott`, the removed `.sub` files) in code, configs and docs finds nothing.

## Stage 2: YAML config layer (no behaviour change)

One schema, validated at load time (dataclasses + `yaml.safe_load`; no new heavy dependency), with CLI overrides
(`--set bo.algo=EI`) and the fully resolved config written to the results directory.

```yaml
name: si_A
experiment:
  pattern: data/si/A_1758_PACBED_rotated_cropped_corner57mrad.tif
  vacuum_ref: data/si/A_1750_vac_PACBED_rotated_cropped_corner57mrad.tif
  preprocess:                      # applied to the exp pattern and vacuum ref identically
    dead_pixels: {method: none}    # none | median3 | mask_file
    background: {method: none}
    center: auto                   # auto (BF-disk centroid) | [row, col]
    crop: null                     # null | [M_row, M_col] around the centre
calibration:
  convergence_angle_mrad: 30.0
  sampling: {method: bf_disk, threshold: 0.5, robust: false}   # or {method: fixed, mrad_per_px: 0.999}
  rotation_deg: 0.0                # sim → exp in-plane rotation (Stage 4)
  flip: none                       # none | transpose (handedness, Stage 4)
specimen:
  cif: data/si/one_layer_Si_110_77A.cif
  extent_A: [77.3, 77.3]
  frozen_phonons: {enabled: false, n_configs: 20, sigmas: {Si: 0.1}, seed: 42}
simulation:
  energy_eV: 300000
  semiangle_mrad: 30.0
  defocus_A: 0
  aberrations: {}
  lateral_sampling_A: 0.115
  slice_thickness_A: 3.8
  parametrization: lobato
  projection: finite
  max_angle_mrad: 40.1             # Stage 4: auto = exp half-diagonal + margin, validated vs anti-alias cutoff
  scan: {mode: window, start_A: [35, 35], end_A: [40, 40], step_A: 0.3}   # Stage 3 adds mode: unit_cells
  thickness: {mode: single}        # Stage 5 adds exit_planes
  device: gpu
postprocess:                       # simulation only; all in exp pixels, after resampling to the exp grid
  resample: {method: area, oversample: 8}
  crop: null
  detector_blur_px: 1.0
  intensity: {mode: vacuum_calibrated, scale: 1000}   # | sum | raw
bo:
  params:
    thickness_A: [10, 500]
    tilt_row_mrad: [-10, 10]       # exp frame (Stage 4); identical to abTEM tilt_x while rotation=0, flip=none
    tilt_col_mrad: [-10, 10]
  algo: EICF                       # EI | KG | TS | Random | EICF
  n_init: 7
  max_iter: 50
  manual_init: []
  trial: 0
  reduction: {type: square, num_tiles: 3}
  tile_scale: auto                 # auto = sqrt(actual pixels per tile); or explicit list
  loss: {type: SSE, dp_pow: 1}
  eicf: {eps_base: 10, eps_c: 1.5}
  gp: {fixed_noise: 1.0e-6}
output:
  dir: ~/scratch/bott-runs
  save_images: true
  cache: true                      # keyed by a hash of the simulation-relevant config + exact (t, tx, ty)
```

- [ ] `bott/config.py`: schema, defaults, validation (paths exist; sampling/angle consistency; bounds),
      `load_config(path, overrides)`, `config_hash()`.
- [ ] `scripts/run_bo.py --config configs/si_A.yaml [--set key=value ...]`.
- [ ] Port every live runner to a config: `si_A`, `si_B`, `si_B_phonon`, `sto38`, `gao`, `hfo`, `synthetic_sto`
      (plus `_base.yaml` for shared defaults). Configs that keep the old `zoom` GT handling set
      `experiment.legacy_zoom_to_sim: true`. That path is deprecated, not deleted, until the team decides.
- [ ] Generic `scripts/slurm/submit.sub` (config + overrides) and `sweep.sh` (trials × algos × overrides).
- [ ] Results layout: `<output.dir>/<name>/<config_hash>/<algo>/trial_<n>.pt` + `config.resolved.yaml`. Fixes
      today's long, repetitive problem names. The simulation cache key no longer rounds parameters to integers.
- [ ] `scripts/analysis/plot_convergence.py` replaces `plot.ipynb` / `test.ipynb`. It reads `n_init` from the
      checkpoint instead of assuming 2.

Acceptance: for each ported config, the golden patterns and first BO proposals match the old runner bit-for-bit
(same seed). Then `scripts/runners/` is deleted.

## Stage 3: Forward-model restructuring and fixes

Split the pipeline into three explicit modules, each a pure function of (config, inputs):

- `bott/experiment.py`: load → preprocess (dead pixels, background, centre, crop) → calibrate (`mrad_per_px`,
  centre). Returns `ExpPattern(image, vacuum, mrad_per_px, center_px, shape)`.
- `bott/simulation.py`: abTEM wrapper (a merge of `physics_models.simulate_cbed` and `SimuAbTEM` from
  `refactor_CHL:bott/gradient.py`). Returns `SimPattern(stack[n_t, ny, nx], angular_sampling, thicknesses)`.
- `bott/detector.py`: maps `SimPattern` → exp grid: rotation/flip + area-weighted resampling (one interpolation), then
  crop, then blur in px, then intensity scaling. **Applied to every simulated pattern, including a synthetic ground
  truth.** Today the blur lives in `optimization.py` and the synthetic GT is never blurred.

Fixes, each behind a config switch (default = old behaviour) and each with a test:

| Fix | Switch | Test / benchmark |
|---|---|---|
| Commensurate scan: an integer number of unit cells, with a step that divides the cell | `simulation.scan.mode: unit_cells` | zero-tilt PACBED antisymmetry < 1e-3 (today: 1.3 % with the 5×5 Å window) |
| Robust BF calibration (percentile threshold, plausibility check) | `calibration.sampling.robust: true` | hot-pixel test passes; A/B still give 0.999 mrad/px |
| Blur moved into `detector.py`, synthetic GT included | always (pure refactor for the exp path) | golden exp-path patterns unchanged; synthetic GT is now a zero-loss point |
| Tile scale = √(actual pixels per tile) | `bo.tile_scale: auto` | 80² / 3 → 26, 26, 28 px tiles |
| Remove `OptimizationProblem.evaluate_true`'s default-params trap | n/a | test that it uses the configured params (or delete it) |
| `detector_angle` falsy → UnboundLocalError; `'mps'` passed to abTEM | n/a | unit tests |

Benchmark: on Si-A/B, compare the old and new scan modes. Report the time per simulation, and how far the best (t, tilt)
found moves (3 trials each). Decide the default from that.

## Stage 4: In-plane rotation and the experimental frame

Principle: **simulate the crystal upright** (crystal axes along the abTEM x/y axes, as the CIF defines them), then
**rotate the simulated diffraction pattern into the experimental frame**. The experimental pattern is never
interpolated; it stays exactly as measured. Tilts are parameterised and reported **in the experimental frame**.

### Conventions (to be pinned down by tests before any code depends on them)

- Sim frame S: abTEM arrays are `(..., kx, ky)`, i.e. axis −2 = x and axis −1 = y. Verified 2026-12-08: `tilt_x`
  changes the row (axis −2) asymmetry and `tilt_y` the column asymmetry.
- Exp frame E: detector image `(row, col)`. Angles are k_E = ((row − r0), (col − c0)) · s, in mrad.
- Sim → exp map: **k_E = R(θ) · F · k_S**, with F ∈ {I, swap} (handedness) and
  R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]] acting on (row, col) column vectors. Positive θ turns +row towards +col.
  With `imshow(origin='upper')` (rows down, cols right) that should look counter-clockwise on screen. **Verify by test,
  not by eye.**
- Resampling: for each exp output sub-pixel at k_E, sample the sim at k_S = F⁻¹ R(−θ) k_E. Rotation and swap have
  |det| = 1, so the solid-angle factor stays (s_E / s_S)², and area weighting and intensity conservation carry over
  unchanged.
- Tilt: a small specimen-tilt vector transforms like k. BO proposes τ_E = (τ_row, τ_col), and abTEM receives
  (tilt_x, tilt_y) = F⁻¹ R(−θ) τ_E. The reported tilt is τ_E. The sign relation between abTEM's `tilt` and the
  physical specimen/beam tilt direction is a separate question, recorded but not needed for fitting.
- Angular coverage: the sim must cover the exp grid's corners after rotation:
  `max_angle_sim ≥ s · ½·√(M_row² + M_col²)` (A: 56.5 mrad), and `max_angle_sim ≤` the anti-alias cutoff
  λ/(3·Δx) (A at 0.115 Å: 57.0 mrad, so it just fits; B, 112² at 0.999 mrad/px: 79.1 mrad, needs Δx ≤ 0.083 Å).
  The config loader enforces both and suggests `lateral_sampling_A` when the second fails.

### Tasks

- [ ] Tests first:
  1. Rotate a synthetic asymmetric pattern (an off-centre Gaussian at known k_S) by θ = +30°, and assert that the
     peak lands at R(θ)k_S in exp pixels. Repeat with `flip: transpose`.
  2. Round trip: resample(sim, θ) vs resample(rotate_sim_array(sim, θ), 0), within interpolation tolerance.
  3. Tilt frame: simulate a thick crystal with τ_E along +row for θ ∈ {0, 30°, −8°}. The antisymmetric part of the
     resampled pattern must point along +row in every case.
  4. Intensity is conserved for θ ≠ 0.
- [ ] Extend `resample_to_angular_grid` (or a new `detector.map_to_exp`) with `rotation_deg` and `flip`.
- [ ] Re-derive the Si data path from the **raw** 128² TIFFs: centre + crop only, no rotation. Recover θ by fitting
      (`scripts/calibrate/fit_rotation.py`: registration of a zero-tilt sim against the exp pattern on an annulus
      outside the BF disk). The offline rotation applied to today's files is `scipy.ndimage.rotate(raw, −8°)` (recovered
      2026-12-08). On the raw data, expect |θ| ≈ 8° (the inverse of that offline rotation). Its sign in the R(θ)
      convention above is not yet established, because scipy's angle convention has not been mapped onto R(θ). Fix it
      with test 1, together with the handedness question (finding D in the review).
- [ ] Compare on Si A/B: (old) offline-rotated exp + θ = 0, vs (new) raw exp + fitted θ. Report the best (t, τ),
      the loss, and the BF-edge blur fit for each. The new path should remove the offline interpolation blur from the
      exp data.

## Stage 5: Thickness via abTEM exit planes

abTEM 1.0: `Potential(..., exit_planes=N)` returns the wave after every N slices, so one multislice to t_max gives
PACBEDs at all intermediate thicknesses. `refactor_CHL:bott/gradient.py:SimuAbTEM` already plumbs `exit_planes`; port
that.

- Thickness grid: choose `slice_thickness_A` commensurate with the CIF stacking period (Si [110]: c = 7.734 Å, so use
  3.867 Å = c/2 rather than 3.8) so that every exit plane is a whole-layer thickness. The loader validates this. Today
  the thickness is quantised to whole CIF cells (7.73 Å steps, `ceil(t/c)·c`); exit planes give c/2 or finer.
- Memory: averaging over scan positions must happen inside the dask graph, before `compute()`. A naive
  289 positions × ~130 planes × 317² × 4 B is ≈ 15 GB. Benchmark peak GPU and host memory (host RAM is the tighter
  limit on the dev box).

### 5a. Required: exit-plane model, BO unchanged

- [ ] `simulation.thickness: {mode: exit_planes, every_n_slices: 1, max_A: 500}`. The physics call returns the full
      stack. For a BO proposal t, simulate up to the plane at or above t and use the plane nearest t. That has the same
      cost as today, finer thickness resolution, and caches the whole stack for diagnostics.
- [ ] Post-BO polish: one simulation to t_max at the best tilt, then argmin of the loss over all planes, reporting
      t* and the loss-vs-thickness curve. This costs a single extra simulation.
- [ ] Equivalence test: the plane at thickness t from one long run vs a separate single-thickness run at t. Must
      agree to numerical precision for a static potential, and within phonon noise for frozen phonons with a fixed seed.

### 5b. Optional upgrade: feed all thicknesses into the BO

Every evaluation simulates to t_max at the proposed tilt (about 2× today's mean cost per evaluation, since today
t ~ U[10, 500]) and yields N_t observations. Two variants to benchmark against the 3-D baseline:

- **B1, profile objective:** BO over tilt only (2-D). f(τ) = minₜ loss(t, τ), with t* recorded per evaluation.
  Smallest change to EI/KG/TS; EICF needs its tile outputs at t*(τ).
- **B2, all planes as observations:** keep the 3-D GP and add all N_t points (t_i, τ) per evaluation (subsampled if the
  GP gets large: 50 evals × 130 planes = 6.5k points). EICF tile outputs come per plane.

Benchmark: synthetic GT (known answer) and Si A/B, 5+ trials each. Measure simulations to reach |Δt| < 2 Å and
|Δτ| < 0.5 mrad, wall time (simulation + GP + acquisition), and the final loss. Default stays 5a unless 5b wins clearly.

## Stage 6: Documentation and hand-off

- [ ] README: install (`environment.yml`, `pip install -e .`), quick start with `configs/si_A.yaml`, the frame
      conventions figure, and how to add a new material/dataset.
- [ ] `data/README.md` provenance; `archive/README.md` inventory; CHANGELOG entries for every default flip, with numbers.
- [ ] Final report (artifact + repo + Obsidian): implementation, benchmarks, compatibility matrix, open questions.

---

## Compatibility matrix (planned; every cell "untested" until its stage reports)

| Feature ↓ / setting → | static potential | frozen phonons | EI / KG / TS / Random | EICF | exp GT | synthetic GT | square tiles | domain tiles | legacy zoom-GT path |
|---|---|---|---|---|---|---|---|---|---|
| Config layer (S2) | parity | parity | parity | parity | parity | parity | parity | parity | parity (deprecated) |
| Commensurate scan (S3) | yes | yes | n/a | n/a | yes | yes | n/a | n/a | yes |
| Blur in detector model (S3) | yes | yes | yes | yes | yes | yes (GT now blurred) | yes | yes | yes |
| Rotation + flip (S4) | yes | yes | yes | yes | yes | yes (GT rotated too) | yes | tiles defined in exp frame | **unsupported** (zoom path resamples the GT) |
| Exit planes 5a (S5) | yes | expected (verify ensemble averaging per plane) | yes | yes | yes | yes | yes | yes | yes |
| All-thickness BO 5b (S5) | yes | expected | B1: yes · B2: yes | B1: needs t*(τ) tiles · B2: per-plane tiles | yes | yes | yes | yes | unsupported |

## Decisions for review

1. Stage order: Stage 4 (rotation) before Stage 5 (exit planes)? They are independent once Stage 3 lands.
2. Keep or retire the legacy zoom-GT path (STO38, GaO, HFO, simulated runners) after Stage 2? Re-running those on the
   calibrated path needs vacuum references, which exist only for Si.
3. Default scan mode after the Stage 3 benchmark: unit cells costs about 5× more probe positions than the 5×5 Å window
   (or a coarser step).
4. Detector blur default: σ = 1 px today; the vacuum-edge fit says 0.75 px (with offline-rotation blur included).
   Re-fit after Stage 4 removes the offline rotation.
5. Should θ (and possibly a sampling-scale factor) become BO parameters, or stay fixed calibrations?
6. Fate of `archive/` outputs: strip in place (history keeps them), or move the archive to a separate branch?
7. Which data files are canonical inputs vs intermediates (e.g. `260628_rot13_resized.tiff`, `pacbed_1_deadpix_rot_crop.tiff`
   are already rotated/resized offline, so their geometry is unknown without the raw files).
