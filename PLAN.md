# BOTT clean-up and refactor plan

Status: **draft for review**, revision 2 (2026-12-08: rotation/tilt convention and TDD rules from review). Branch: `chl-dev` (from `resize-sim` @ a270b95).
Evidence for every "broken / stale / works" statement below is in
`docs/reports/2026-12-08-bott-codebase-review.html` (execution results of every runner and notebook).

## Goals

1. A repo where every tracked file is either package code, a config, a script, data with provenance, docs, or
   explicitly archived. No loose files at the root.
2. Reproducible runs: one entry point driven by a YAML config. Results carry the resolved config. No notebooks
   outside `archive/`.
3. A forward model whose geometry is explicit and tested: calibration, in-plane rotation, tilt frame, cropping,
   resampling, detector blur and intensity scaling. Tilts and rotation are given in the **detector frame**; the crystal
   is always simulated upright.
4. Thickness handled through abTEM exit planes, with "feed all thicknesses to BO" available as an opt-in upgrade.

## Ground rules

- One stage = one branch off the previous stage (`chl-dev/s0-baseline`, `chl-dev/s1-cleanup`, ...). Commit in logical
  units. Nothing is merged into `chl-dev` or pushed without explicit approval.
- **Test-driven, with logical commits.** For every unit of behaviour: write the failing test, run it and see it fail
  for the expected reason, implement, and see it pass. Each commit is one logical unit (test + the code that makes it
  pass, or a pure refactor with tests unchanged). The message says what changed and why. Expected-to-fail tests for
  later stages are committed as `xfail(strict=True)`, so the suite stays green and a fix that lands early is noticed.
- Run the full suite at the end of every stage and report pass/fail counts.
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
    flip: none                     # none | ud | lr | transpose: bring the exp pattern into the simulator's
                                   # handedness (tilt_y along +row, tilt_x along +col). Q2
    center: auto                   # auto (BF-disk centroid) | [row, col]
    crop: null                     # null | [M_row, M_col] around the centre
calibration:
  convergence_angle_mrad: 30.0
  sampling: {method: bf_disk, threshold: 0.5, robust: false}   # or {method: fixed, mrad_per_px: 0.999}
  inplane_rotation_deg: 0.0        # θ0: crystal in-plane rotation in the detector frame (Stage 4); used when
                                   # bo.params.inplane_rotation_deg is not optimised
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
postprocess:                       # simulation only; applied to the raw position-averaged PACBED (Stage 3/4)
  resample: {method: area, oversample: 8}
  crop: null                       # exp field of view by default
  detector_blur_px: 1.0            # in exp pixels, after resampling
  intensity: {mode: vacuum_calibrated, scale: 1000}   # | sum | raw
bo:
  params:
    thickness_A: [10, 500]
    tilt_y_mrad: [-10, 10]         # detector frame, along +row (Stage 4)
    tilt_x_mrad: [-10, 10]         # detector frame, along +col (Stage 4)
    inplane_rotation_deg: null     # null = fixed at calibration.inplane_rotation_deg; [lo, hi] = optimise θ (Stage 4)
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
- `bott/detector.py`: operates on the **raw, position-averaged PACBED**, right after scan averaging (per-position CBEDs
  are never interpolated). In order: in-plane rotation by θ → crop to the exp field of view → resample to the exp
  sampling → detector blur (σ in exp px) → intensity scaling. Rotation, crop and resampling are carried out as **one
  area-weighted interpolation** (each exp output sub-pixel is pulled back through the rotation onto the raw sim
  grid). That is mathematically the same sequence without three successive interpolations, and a test checks it
  against the literal sequence (Q3). **Applied to every simulated pattern, including a synthetic ground truth.**
  Today the blur lives in `optimization.py` and the synthetic GT is never blurred.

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

## Stage 4: In-plane rotation, tilt in the detector frame

Principle (decided 2026-12-08): simulating the crystal **upright** is cheapest, so the crystal is always simulated
upright and in-plane rotation is emulated on the pattern. The user gives (t, θ, tilt_y, tilt_x) with the tilts in the
**detector frame**. The forward model rotates the tilt vector into the upright-crystal frame, simulates, and rotates
the final pattern by θ. The result is the pattern of a crystal rotated in-plane by θ and tilted by (tilt_y, tilt_x) as
seen on the detector.

### Frames and conventions

- **Detector frame D:** the exp pattern after initial preprocessing (including the optional `flip` that makes its
  handedness match the simulator), arrays `(row, col)`. **tilt_y is along increasing row index, tilt_x along increasing
  column index.**
- **Crystal / simulator frame C:** the simulator wrapper's output, also `(row, col)`, with the crystal upright: CIF
  y along +row, CIF x along +col. abTEM itself returns `(…, kx, ky)` arrays (verified 2026-12-08: abTEM `tilt_x`
  acts on axis −2 = rows), so the wrapper **transposes abTEM's last two axes** to `(ky, kx)` and passes
  `tilt=(tilt_x_C, tilt_y_C)` to abTEM. `SimuAbTEM` on `refactor_CHL` uses the same transpose.
  - **Consequence:** today's runners compare untransposed abTEM arrays with the exp image, so their `tilt_x` acts along
    rows. Under the new convention, old results read as (tilt_x, tilt_y) swapped, and the pre-rotated Si A/B files
    need `flip: transpose` to keep their old alignment, if that alignment was correct (Q2).
- **Rotation sign (Q1):** proposed: θ > 0 rotates the crystal and its pattern **counter-clockwise as displayed with
  `imshow(origin='upper')`**, i.e. a feature at +col (right) turned by +90° lands at −row (up). That matches
  `scipy.ndimage.rotate` and PIL, to be confirmed by test. With vectors written as (x, y) = (col, −row) (y up on
  screen), R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]].
- **Forward model for (t, θ, τ_D):**
  1. τ_C = R(−θ) τ_D. The crystal rotated by θ under detector-frame tilt τ_D equals the upright crystal under tilt
     R(−θ)τ_D, because tilt is a vector in the specimen's angular frame.
  2. Simulate the upright crystal with tilt τ_C → raw position-averaged PACBED P_C on the sim grid.
  3. Detector model: P_D(k) = P_C(R(−θ) k), i.e. the pattern turned by +θ. Then crop to the exp field of view,
     resample to exp sampling, blur (px), scale.
  Rotation is area-preserving (|det R| = 1), so the solid-angle factor stays (s_exp/s_sim)² and intensity
  conservation carries over.
- **Angular coverage:** the raw PACBED must cover the exp field of view's corners for **every** θ. The corner radius is
  rotation-invariant, so the requirement is `max_angle_sim ≥ s · ½·√(M_row² + M_col²)` (A: 56.5 mrad) and
  `≤` the anti-alias cutoff λ/(3·Δx) (A at 0.115 Å: 57.0 mrad, just fits; B at 112² and 0.999 mrad/px: 79.1 mrad,
  needs Δx ≤ 0.083 Å). The config loader enforces both and suggests a `lateral_sampling_A` when the second fails.

### θ as an optional BO parameter

- `bo.params.inplane_rotation_deg: null` → θ fixed at `calibration.inplane_rotation_deg`.
  `[lo, hi]` → θ becomes a 4th continuous BO dimension (with t, tilt_y, tilt_x), bounded by that range.
- The range exists to remove **symmetry-induced degeneracy**. If the crystal has an n-fold rotation axis along the
  beam, θ and θ + 360°/n give identical patterns at the same detector-frame tilt, so the range should span at most
  360°/n (Si [110]: 2-fold, ≤ 180°). Projection can add near-symmetries (e.g. a 3-fold axis looks 6-fold to
  first order), so ranges narrower than 360°/n around a calibrated θ0 are recommended. The loader warns when the range
  exceeds 360°/n for the axis order the user declares (`specimen.rotation_symmetry_order`), or a value detected from
  the CIF (Q4).
- Changing θ changes τ_C, so every new θ needs a new simulation; there is no post-hoc rotation shortcut except at
  τ_D = 0. The cache key includes θ.
- EICF tiles stay defined in the detector frame (they partition the exp grid), so they are unaffected by θ.

### Tasks (each: failing test → implementation → commit)

- [ ] Simulator wrapper transposes to `(ky, kx)`. Test: a tilt along abTEM x shows up along columns of the wrapper
      output (antisymmetry metric from the review).
- [ ] Pattern rotation. Test: an off-centre Gaussian at +col, rotated by +90°, lands at −row (pins Q1). The single
      interpolation matches the literal rotate → crop → resample sequence within interpolation tolerance. Intensity is
      conserved for θ ≠ 0.
- [ ] Tilt transform. Test: for θ ∈ {0°, 30°, −8°}, simulate a thick crystal with τ_D = (0, +8 mrad), i.e. along +col.
      The antisymmetric part of the detector-frame pattern must point along ±col with the same sign for every θ.
      Repeat with τ_D along +row.
- [ ] Equivalence test (the defining property). Rotate the **atoms** of a small cell by θ in abTEM, simulate with tilt
      τ_D, and compare with upright-simulate(R(−θ)τ_D) + rotate-pattern(θ). They should agree to within interpolation
      error, using a supercell large enough that the rotated cell's periodic boundary does not matter (or a disordered
      check). This test validates the whole convention end to end.
- [ ] Exp preprocessing `flip` (none/ud/lr/transpose) with tests on asymmetric synthetic images.
- [ ] θ as a BO dimension: bounds plumbing, cache key, checkpoint and resume, reporting. Test: on synthetic GT made
      at a known (t, θ, τ_D), BO recovers θ within tolerance.
- [ ] `scripts/calibrate/fit_rotation.py`: estimates θ0 by registering a zero-tilt simulation against the exp pattern on
      an annulus outside the BF disk. Used to initialise or narrow the BO range.
- [ ] Data path: start from the raw 128² Si TIFFs (centre + crop + flip only, no offline rotation). Compare (old)
      offline-rotated files vs (new) raw + θ (fixed from the fit, and optimised in a range). Report best (t, θ, τ),
      loss, and the re-fitted blur.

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
| Rotation, fixed θ (S4) | yes | yes | yes | yes | yes | yes (GT through the same model) | yes | tiles in detector frame | **unsupported** (zoom path resamples the GT) |
| Rotation as BO param (S4) | yes | yes | yes (4-D) | yes (4-D) | yes | yes | yes | yes | unsupported |
| Exit planes 5a (S5) | yes | expected (verify ensemble averaging per plane) | yes | yes | yes | yes | yes | yes | yes |
| All-thickness BO 5b (S5) | yes | expected | B1: yes · B2: yes | B1: needs t*(τ) tiles · B2: per-plane tiles | yes | yes | yes | yes | unsupported |

## Open questions (pending decision)

Q1. Sign of θ: positive = counter-clockwise as displayed with `imshow(origin='upper')` (same as `scipy.ndimage.rotate`)?
Q2. Handedness of the existing Si data: decide the exp `flip` empirically (best loss over flip ∈ {none, transpose} with
    θ optimised), start from the raw 128² files, and stop using the offline-rotated A/B files?
Q3. Rotation → crop → resample as one combined interpolation (tested equal to the literal sequence), rather than three
    successive interpolations?
Q4. Symmetry range for θ: user-declared `rotation_symmetry_order` plus a warning, or auto-detect the beam-axis
    rotation order from the CIF (spglib)?
Q5. θ off by default (fixed from the calibration script), with optimisation opt-in?
Q6. Commit granularity: test and implementation in one commit (green history), or a separate red-test commit first?
Q7. Stage order: rotation (S4) before exit planes (S5)?
Q8. Which legacy experiments carry forward to configs (STO28 broken, STO38, GaO, HFO, simulated)? Do raw (unrotated,
    unresized) files exist for GaO (`260628_rot13_resized.tiff`) and HFO (`pacbed_1_deadpix_rot_crop.tiff`)?
Q9. Scan default: switch to whole-unit-cell scanning if the S3 benchmark moves the best tilt by more than 0.5 mrad
    (or a threshold you choose)?
Q10. Blur default: re-fit σ from the raw-data vacuum after S4 and make that the default?
Q11. Deletions: OK to delete the files verified broken or redundant, or should Dasol and Poompol sign off first?
Q12. Archive: strip notebook outputs in place (history keeps the originals)?
Q13. Data paths in configs: relative to the repo, with a `BOTT_DATA` env var for data that lives elsewhere?
