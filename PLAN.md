# BOTT clean-up and refactor plan

Status: **executed** (2026-12-08). Stages S0–S4 and S6 are done on stacked branches `chl-dev-s0-baseline` …
`chl-dev-s6-cleanup`; S5 (exit planes) was folded into S3. Results, benchmarks, judgement calls and the measured
compatibility matrix: `docs/reports/2026-12-08-bott-refactor-report/index.html`. Plan text below is revision 3
(decisions on Q1–Q13; quanpty/PtyRAD diffraction and tilt convention adopted once and for all; scope narrowed to Si
+ quanpty-simulated data). Branch: `chl-dev` (from `resize-sim` @ a270b95).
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
4. **One documented convention, the same as quanpty and PtyRAD**, adopted once and for all (Stage 4,
   `docs/conventions.md`): patterns are `(…, ky, kx)` arrays, tilt is the PtyRAD object tilt `[tilt_y, tilt_x]`,
   and θ > 0 turns the crystal counter-clockwise as displayed. A BOTT tilt can be fed to PtyRAD as its tilt
   correction with no conversion.
5. Scope during the refactor: the existing **Si** data (A, B, B-phonon) and **synthetic test data simulated with
   quanpty**. STO, GaO, HfO₂ and the old synthetic-STO runner are archived, not ported.
6. Thickness handled through abTEM exit planes, with "feed all thicknesses to BO" available as an opt-in upgrade.

## Core questions (from round 8 on; review at the start and end of every round)

BOTT's purpose is a general optimisation method for parameter retrieval for downstream work. PtyRAD reconstructions
are the final experimental validation. Every round states what it changes for each question, and its report opens
with their status (user, 2026-12-09).

1. **Initialisation.** How do we better initialise the BOTT search from the experimental pattern?
2. **Start.** What value does each fit start from (method, value, bounds)?
3. **Result.** What value did BOTT find, and how close was it to the start (the quality of the initial guess)?
4. **Arbiter.** Do the BOTT values give a good PtyRAD reconstruction, and if not, is it the BOTT value or PtyRAD
   parameter tuning?

| Round | 1 Initialisation | 2 Start | 3 Result vs start | 4 PtyRAD |
|---|---|---|---|---|
| 7 | 2-fold centre with a gate; fallback +-17, then a hand-set wide pass | per dataset in the round-7 report | 2-fold within 3.5 mrad on 18/29 | 29 reconstructions; 25 flagged for re-run |
| 8 | BF & DF seed (sim 24/24, data 19/29 within 3.3 mrad); candidate screen by windowed loss (9/13, failures flagged); I_BF thickness (56 A rms); window rule | seed 19, screen 9, wide search 4 (proposed, not yet run) | measured against round-7 BOTT only; BOTT's tilt has the lowest loss of every start (13/13, 4/4 on 1804-1808) | not answerable: reconstructions limited by PtyRAD settings (sub-scan updates, aberration-free probe); 2.5 mrad not resolved (1806) |
| 9 | implement in `bo`; PACBED sensitivity to tilt, thickness, C10, C12, C21, C23 (exploratory) | recorded per dataset | re-fit of all 29 from the new starts: a new set of estimates | - |
| 10 | no change; PtyRAD lean supports the BF/DF seed | - | 1804-1808: PtyRAD puts the y tilt between BOTT and the start | 20 thin datasets: thickness within 21 % and lean < 3 mrad on 19 (not 1744); 8 images resolved, 12 not clean (PtyRAD or probe suspected) |
| 11 | - | - | - | simulated Si [110] at 0-35 mrad: how accurate is PtyRAD itself? |
| 12 | - | - | - | refine the PtyRAD reconstructions of the 20 thin datasets |

## Ground rules

- One stage = one branch off the previous stage (`chl-dev/s0-baseline`, `chl-dev/s1-cleanup`, ...). Commit in logical
  units. Nothing is merged into `chl-dev` or pushed without explicit approval.
- **Test-driven, with logical commits.** For every unit of behaviour: write the failing test, run it and see it fail
  for the expected reason, implement, and see it pass. Each commit is one logical unit (test + the code that makes it
  pass, or a pure refactor with tests unchanged). The message says what changed and why. Expected-to-fail tests for
  later stages are committed as `xfail(strict=True)`, so the suite stays green and a fix that lands early is noticed.
- Run the full suite at the end of every stage and report pass/fail counts.
- **Test and implementation go in one commit** (decided, Q6), so every commit in history is green.
- Behaviour-changing fixes are config switches whose **default reproduces the current behaviour** until a benchmark
  justifies flipping the default. Each flip is recorded with its numbers in `CHANGELOG.md`. Two deliberate exceptions,
  both decided 2026-12-08: the **diffraction/tilt convention** (Stage 4) is switched once with no legacy switch, using
  an exact mapping for old results; and **detector blur defaults to none** in new configs (ported Si configs set the
  old σ = 1 px explicitly).
- Benchmark data and outputs live under `~/scratch/bott-bench/`, never on network mounts.
- Deletions need sign-off from Dasol and Poompol first (decided, Q11). Several runners and `.sub` files encode their
  cluster workflows.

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
  - `simulate_cbed` for code_A and code_B params at 3 fixed (t, tx, ty). These also anchor the Stage 4 convention
    switch through the exact old→new mapping.
  - The first 3 BO proposals of code_A EICF with a fixed seed and `n_init=3`.
- [ ] Baseline benchmark (`scripts/bench/bench_forward.py`): wall time and peak GPU memory per simulation for code_A,
      code_B, code_Bph. Today's number (RTX 5000 Ada): about 13 s for Si-A.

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

Out of scope for the refactor (decided, Q8), so **archived, not deleted**: `STO38_runner.py`, `GaO_runner.py`,
`HFO_runner.py`, `simulated_runner.py` (synthetic STO) and their `.sub` / `submit-loop-*.sh` files go to
`archive/runners/`. Their data and CIFs move to `data/legacy/`. `archive/README.md` records the last commit at which
each one ran (all four executed on 2026-12-08 at a270b95). They are not ported to configs.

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
- Strip outputs in place with `nbstripout` (decided, Q12; history keeps the originals, the tip gets light).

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

- [ ] `git mv` the three Si runners (`code_A`, `code_B`, `code_Bph`) to `scripts/runners/` and their `.sub` files to
      `scripts/slurm/` (kept until Stage 2 parity); the rest to `archive/runners/` as above.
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
experiment:                        # paths: absolute, or relative to THIS config file's directory (Q13)
  pattern: ../data/si/A_1758_PACBED_rotated_cropped_corner57mrad.tif
  vacuum_ref: ../data/si/A_1750_vac_PACBED_rotated_cropped_corner57mrad.tif
  preprocess:                      # applied to the exp pattern and vacuum ref identically
    dead_pixels: {method: none}    # none | median3 | mask_file
    background: {method: none}
    flip: none                     # none | ud | lr | transpose: bring the exp pattern into the convention frame
                                   # (rows = ky, cols = kx, as in quanpty/PtyRAD). Q2
    center: auto                   # auto (BF-disk centroid) | [row, col]
    crop: null                     # null | [M_row, M_col] around the centre
calibration:
  convergence_angle_mrad: 30.0
  sampling: {method: bf_disk, threshold: 0.5, robust: false}   # or {method: fixed, mrad_per_px: 0.999}
  inplane_rotation_deg: 0.0        # θ0, from scripts/calibrate/fit_rotation.py (Stage 4). θ > 0 = crystal turned
                                   # counter-clockwise as displayed. Fixed unless bo.params.inplane_rotation_deg is set
specimen:
  cif: ../data/si/one_layer_Si_110_77A.cif
  extent_A: [77.3, 77.3]
  rotation_symmetry_order: auto    # n-fold axis along the beam; auto = detected from the CIF (Q4), or an integer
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
  detector_blur: none              # none (default) | {sigma_px: 0.75} | auto. Gaussian σ in exp pixels, applied after
                                   # resampling. auto = fit σ to the vacuum reference (Stage 3). Q10
  intensity: {mode: vacuum_calibrated, scale: 1000}   # | sum | raw
bo:
  params:
    thickness_A: [10, 500]
    tilt_y_mrad: [-10, 10]         # PtyRAD object tilt, detector frame: + moves contrast toward +row (Stage 4)
    tilt_x_mrad: [-10, 10]         # PtyRAD object tilt, detector frame: + moves contrast toward +col (Stage 4)
    inplane_rotation_deg: null     # null (default) = fixed at calibration θ0; [lo, hi] = optimise θ (Stage 4, Q5)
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
  dir: /home/<user>/scratch/bott-runs   # absolute, or relative to the config file; `~` is expanded
  save_images: true
  cache: true                      # keyed by a hash of the simulation-relevant config + exact (t, tx, ty)
```

- [ ] `bott/config.py`: schema, defaults, validation (paths exist; sampling/angle consistency; bounds),
      `load_config(path, overrides)`, `config_hash()`.
- [ ] **Paths (decided, Q13):** every input and output path is written in the config. There are no environment
      variables and no search paths. A path is either absolute or relative to the directory of the config file that
      declares it (`_base.yaml` includes resolve against their own file). `~` is expanded. `config.resolved.yaml`
      records the absolute paths plus the file hashes of the pattern, vacuum reference and CIF.
- [ ] `scripts/run_bo.py --config configs/si_A.yaml [--set key=value ...]`.
- [ ] Port the Si runners to configs: `si_A`, `si_B`, `si_B_phonon` (plus `_base.yaml` for shared defaults). They set
      `detector_blur: {sigma_px: 1.0}` explicitly to reproduce the runners. The old `ndimage.zoom` GT path is used only
      by the archived non-Si runners, so it is **not ported**; it is removed in Stage 3.
- [ ] `configs/synthetic_si_quanpty.yaml`: ground truth from a quanpty-simulated PACBED at known (t, θ, τ)
      (Q14). `experiment.pattern` points at a file made by `scripts/synthetic/make_quanpty_pacbed.py`, which writes
      the truth parameters to a sidecar `.json` that the analysis scripts read.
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
| Blur `auto`: fit σ (exp px) by least squares between the vacuum reference and the simulated vacuum disk passed through the same detector model (resample → blur) | `postprocess.detector_blur: auto` | recovers σ within 0.05 px on a synthetic disk blurred with known σ ∈ {0.5, 1, 1.5}; Si-A vacuum gives ≈ 0.75 px (review measurement) |
| Periodic Si [110] cell: today's CIF has a 2.20 Å seam in x (1.367 Å elsewhere) and 3 % low density. Regenerate from bulk Si with ASE | `specimen.cif` (old file kept for parity) | cell is periodic and at bulk density; symmetry detection gives 2-fold on the new cell; Si-A best (t, τ) compared old vs new cell |
| Blur moved into `detector.py`, synthetic GT included | always (pure refactor for the exp path) | golden exp-path patterns unchanged; synthetic GT is now a zero-loss point |
| Tile scale = √(actual pixels per tile) | `bo.tile_scale: auto` | 80² / 3 → 26, 26, 28 px tiles |
| Remove `OptimizationProblem.evaluate_true`'s default-params trap | n/a | test that it uses the configured params (or delete it) |
| `detector_angle` falsy → UnboundLocalError; `'mps'` passed to abTEM | n/a | unit tests |
| Remove the `ndimage.zoom` GT path (used only by archived runners) | n/a | grep finds no caller |

Benchmark: on Si-A/B, compare the old and new scan modes. Report the time per simulation, and how far the best (t, tilt)
found moves (3 trials each). Decide the default from that.

## Stage 4: Convention, in-plane rotation, tilt in the detector frame

Principle (decided 2026-12-08): simulating the crystal **upright** is cheapest, so the crystal is always simulated
upright and in-plane rotation is emulated on the pattern. The user gives (t, θ, tilt_y, tilt_x) with the tilts in the
**detector frame**. The forward model rotates the tilt vector into the upright-crystal frame, simulates, and rotates
the final pattern by θ. The result is the pattern of a crystal rotated in-plane by θ and tilted by (tilt_y, tilt_x) as
seen on the detector.

### The convention, once and for all (decided 2026-12-08)

BOTT adopts the diffraction-pattern and tilt convention of **quanpty** (`~/altas/workspace/quanpty`), which follows
PtyRAD. It is written up in `docs/conventions.md` (the first commit of this stage) and pinned by tests. There is no
switch back to the abTEM convention.

- **Arrays:** every pattern is `(…, ky, kx)`, shown with `imshow(origin='upper')`: row index = ky (down on screen),
  column index = kx. abTEM returns `(…, kx, ky)`, so the simulator wrapper transposes the last two axes first, as
  quanpty does (`forward/abtem_path.py`: `(t, N, kx, ky) → (t, N, ky, kx)`).
- **Tilt:** `(tilt_y, tilt_x)` in mrad is the **PtyRAD object (crystal) tilt**, not a beam tilt. It is converted to
  abTEM's beam tilt with an axis swap and a sign flip, `abtem_tilt = (−tilt_x, −tilt_y)`. This is quanpty's
  `_ptyrad_tilt_to_abtem`, pinned by quanpty's `test_ptyrad_object_tilt_converts_to_abtem_beam_tilt_with_swap_and_sign`.
  BOTT carries its own copy with the same test, plus a parity test against quanpty that is skipped when quanpty is
  not installed.
  - **Measured 2026-12-08** (Si [110], 200 Å, 300 kV, 30 mrad, transposed output): an object tilt of +3 mrad in tilt_y
    moves the PACBED contrast by +2.8 mrad along **+row**, and +3 mrad in tilt_x moves it by +2.8 mrad along **+col**.
    Negative tilts mirror this. The cross-correlation is quantised to 0.25 mrad px. This is the user's stated
    convention: tilt_y along increasing row index, tilt_x along increasing column index.
  - Downstream: a BOTT `(tilt_y, tilt_x)` is passed to PtyRAD as its tilt correction unchanged, provided PtyRAD sees
    the data with the same `flip`.
- **Detector frame D:** the exp pattern after preprocessing, including the `flip` that brings it into the frame above.
  **Crystal frame C:** the simulator output with the crystal upright (CIF y along +row, CIF x along +col).
- **Rotation sign (decided, Q1):** θ > 0 turns the crystal, and hence its pattern, **counter-clockwise in the final
  (displayed) frame**. In `(row, col)` components this is the standard matrix R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]:
  R(+90°) maps the offset (0, +5) (right) to (−5, 0) (up). `scipy.ndimage.rotate(img, +θ)` turns content the same way.
  Both were checked numerically on 2026-12-08. The same matrix appears as `A3` in quanpty's `compose_affine_matrix`
  (PtyRAD scan rotation, applied as `pos_yx @ A`).
- **Old results:** derived from the definitions above, an old runner result (t, tx_old, ty_old) on exp image E
  reproduces exactly as new (t, tilt_y = −ty_old, tilt_x = −tx_old) on Eᵀ (`flip: transpose`). This holds because
  old_sim(tx, ty)ᵀ = new_sim(tilt_y = −ty, tilt_x = −tx) by construction. With `flip: none` there is no exact mapping,
  since a transposed pattern is that of the mirrored crystal. A golden test checks the mapping against the Stage 0
  patterns. Which `flip` is physically right for the Si data is Q2.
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
  first order), so ranges narrower than 360°/n around a calibrated θ0 are recommended.
- **n is detected from the CIF by default and can be set explicitly (decided, Q4):** `specimen.rotation_symmetry_order:
  auto | <int>`. `auto` runs spglib on the cell and takes the highest-order proper rotation whose axis is the beam
  direction (CIF z). An explicit integer overrides it, and the log states which was used. The loader warns when the
  θ range exceeds 360°/n. If spglib finds only P1 at the default tolerance (a broken cell, such as today's Si CIF
  seam), `auto` falls back to n = 1 with a warning naming the cause.
- Changing θ changes τ_C, so every new θ needs a new simulation; there is no post-hoc rotation shortcut except at
  τ_D = 0. The cache key includes θ.
- EICF tiles stay defined in the detector frame (they partition the exp grid), so they are unaffected by θ.

### Tasks (each: failing test → implementation → one commit)

- [ ] `docs/conventions.md` with the figure: arrays, tilt, θ, frames, old→new mapping, PtyRAD hand-off.
- [ ] Simulator wrapper: transpose to `(ky, kx)` and convert tilt with `(−tilt_x, −tilt_y)`. Tests: (1) the conversion
      unit test copied from quanpty; (2) the contrast-shift test above, i.e. +tilt_y → +row and +tilt_x → +col;
      (3) parity with quanpty's abTEM path at the same probe, potential and tilt (skipped without quanpty);
      (4) the old→new golden mapping.
- [ ] Pattern rotation. Test: an off-centre Gaussian at +col, rotated by +90°, lands at −row (pins Q1). The single
      area-weighted interpolation (decided, Q3) matches the literal rotate → crop → resample sequence within
      interpolation tolerance. Intensity is conserved for θ ≠ 0.
- [ ] Tilt transform. Test: for θ ∈ {0°, 30°, −8°}, simulate a thick crystal with τ_D = (0, +8 mrad), i.e. along +col.
      The antisymmetric part of the detector-frame pattern must point along ±col with the same sign for every θ.
      Repeat with τ_D along +row.
- [ ] Equivalence test (the defining property). Rotate the **atoms** of a small cell by θ in abTEM, simulate with tilt
      τ_D, and compare with upright-simulate(R(−θ)τ_D) + rotate-pattern(θ). They should agree to within interpolation
      error, using a supercell large enough that the rotated cell's periodic boundary does not matter (or a disordered
      check). This test validates the whole convention end to end.
- [ ] Exp preprocessing `flip` (none/ud/lr/transpose) with tests on asymmetric synthetic images.
- [ ] Symmetry detection. Tests: the periodic Si [110] cell → 2; SrTiO₃ [001] → 4 (CIF in `data/legacy/`, used
      only as a test fixture); a P1 cell → 1 with a warning; an explicit integer wins over `auto`.
- [ ] θ as a BO dimension, off by default (decided, Q5): bounds plumbing, cache key, checkpoint and resume, reporting.
      Test: on quanpty-simulated GT made at a known (t, θ, τ_D), BO recovers θ within tolerance.
- [ ] `scripts/calibrate/fit_rotation.py`: estimates θ0 by registering a zero-tilt simulation against the exp pattern on
      an annulus outside the BF disk. Used to initialise or narrow the BO range.
- [ ] Data path: start from the raw 128² Si TIFFs (centre + crop + flip only, no offline rotation). Compare (old)
      offline-rotated files vs (new) raw + θ (fixed from the fit, and optimised in a range). Report best (t, θ, τ),
      loss, and the `auto` blur σ.
- [ ] Synthetic tests with quanpty: `scripts/synthetic/make_quanpty_pacbed.py` simulates Si PACBEDs at a grid of known
      (t, θ, τ_D), resampled to the Si-A detector (80², 0.999 mrad/px) with known blur. quanpty has no in-plane
      rotation option, so θ ≠ 0 truths are made by rotating the **atoms** before quanpty simulates them. That gives a
      ground truth independent of BOTT's upright-plus-rotate path. BO must recover (t, θ, τ) within set tolerances.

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

Benchmark: quanpty-simulated GT (known answer) and Si A/B, 5+ trials each. quanpty's abTEM path also returns exit
planes (`num_exit_planes`), which gives an independent check on the plane-to-thickness mapping. Measure simulations to reach |Δt| < 2 Å and
|Δτ| < 0.5 mrad, wall time (simulation + GP + acquisition), and the final loss. Default stays 5a unless 5b wins clearly.

## Stage 6: Documentation and hand-off

- [ ] README: install (`environment.yml`, `pip install -e .`), quick start with `configs/si_A.yaml`, the frame
      conventions figure, and how to add a new material/dataset.
- [ ] `data/README.md` provenance; `archive/README.md` inventory; CHANGELOG entries for every default flip, with numbers.
- [ ] Final report (artifact + repo + Obsidian): implementation, benchmarks, compatibility matrix, open questions.

---

## Compatibility matrix (planned; every cell "untested" until its stage reports)

Columns cover the scope in Goal 5 (Si exp data and quanpty-simulated GT). Archived materials (STO, GaO, HfO₂) are
not tested. The legacy `ndimage.zoom` GT path is removed in Stage 3.

| Feature ↓ / setting → | static potential | frozen phonons | EI / KG / TS / Random | EICF | Si exp GT | quanpty-simulated GT | square tiles | domain tiles |
|---|---|---|---|---|---|---|---|---|
| Config layer (S2) | parity | parity | parity | parity | parity | new | parity | parity |
| Commensurate scan (S3) | yes | yes | n/a | n/a | yes | yes | n/a | n/a |
| Blur in detector model, none / px / auto (S3) | yes | yes | yes | yes | yes (auto needs a vacuum ref) | yes (auto: unsupported without a vacuum ref; use px) | yes | yes |
| quanpty convention (S4) | yes | yes | yes | yes | yes (old results via the exact mapping, with `flip: transpose`) | yes (same convention by construction) | yes | yes |
| Rotation, fixed θ (S4) | yes | yes | yes | yes | yes | yes | yes | tiles in detector frame |
| Rotation as BO param (S4) | yes | yes | yes (4-D) | yes (4-D) | yes | yes | yes | yes |
| Exit planes 5a (S5) | yes | expected (verify ensemble averaging per plane) | yes | yes | yes | yes | yes | yes |
| All-thickness BO 5b (S5) | yes | expected | B1: yes · B2: yes | B1: needs t*(τ) tiles · B2: per-plane tiles | yes | yes | yes | yes |

## Decisions (2026-12-08)

| # | Question | Decision |
|---|---|---|
| Q1 | Sign of θ | θ > 0 = crystal turned counter-clockwise in the final, displayed frame. R(θ) is the standard matrix in (row, col) components |
| — | Diffraction / tilt convention | quanpty's (PtyRAD): `(ky, kx)` arrays (abTEM output transposed first), object tilt `[tilt_y, tilt_x]` → abTEM beam tilt `(−tilt_x, −tilt_y)`. Adopted once and for all, documented in `docs/conventions.md`, no legacy switch |
| Q3 | One combined interpolation | Yes |
| Q4 | θ symmetry order | Auto-detected from the CIF by default, explicit integer allowed |
| Q5 | θ off by default | Yes; fixed from calibration, optimisation opt-in |
| Q6 | Commit granularity | Test and implementation in one commit |
| Q7 | Stage order | Rotation and convention (S4) before exit planes (S5) |
| Q8 | Legacy experiments | Not ported. Focus on Si and quanpty-simulated test data; STO/GaO/HfO₂ runners archived |
| Q10 | Blur | `none` (default) \| `{sigma_px: …}` \| `auto` |
| Q11 | Deletions | Sign-off from Dasol and Poompol first |
| Q12 | Archive outputs | Strip in place |
| Q13 | Paths | No env vars. Every path explicit in the YAML, absolute or relative to the config file |

| Q2 | Flip / handedness of the Si data | `flip: none` on the raw 4D mean, the frame PtyRAD reconstructs in (`meas_flipT: null`). Si [110] is 2mm, so a transposed PACBED equals the pattern at 90° − θ with the tilt components swapped (0.05 % rel. L1 vs 0.92 % control): the PACBED alone cannot decide, the frame does. The offline-rotated A/B files are no longer used |
| Q9 | Scan default | Unit-cell scan stays the default. Measured on Si 1758 (7×7 grid, 0.5 mrad step): both scans give best tilt (+2.5, +4.5), i.e. no shift at 0.5 mrad, but the 5 Å window raises the loss 60 % (1.093 vs 0.682) and moves the thickness 221 → 215 Å; it is kept as an opt-in fast mode |
| Q14 | quanpty test data | Generated by `scripts/synthetic/make_quanpty_pacbed.py` (Si [110], 199.7 Å, tilt (1.2, −2.1), θ 35°) |
| — | Calibration | BF-disk radius against the 30 mrad aperture (0.9974 mrad/px), not PtyRAD's dk (1.022 mrad/px): 5.6× lower loss |
| — | Centre | The specimen pattern's own BF disk (half-maximum edge fit); the vacuum keeps its own centre |
| — | Si config | `detector_blur: auto` (σ 0.68 px from the vacuum); default elsewhere stays `none` |
| — | Thickness | Profile mode by default (best exit plane per evaluation); direct mode kept |
| — | Frozen phonons | Explicit seeded loop, off by default, separate config `si_1758_phonons.yaml` |

## Open questions (after execution)

1. tilt_y on Si 1758 is weakly constrained by the PACBED loss (runs spread 1.8–2.6 mrad, MEP lean −0.1). Arbiter:
   the fixed-tilt PtyRAD runs on the real data (`scripts/calibrate/make_ptyrad_fixed_tilt.py`).
2. Make frozen phonons the default for experimental data (static BO first, phonon refinement from its optimum)?
3. Plan item 5b (all exit planes as GP observations) is not implemented.
4. Deletions in `archive/pending_removal/` and eventually `bott/legacy/` wait for sign-off (Q11).

## Round 7 decisions (2026-12-08, branch chl-dev-s7-fastsim)

| # | Question | Decision |
|---|---|---|
| R7-1 | Simulator for surveys | `simulation.engine: cupy` (exact), every 2nd exit plane at 600 A; the window mode stays opt-in until round 8 tunes it (round 9 uses the winner) |
| R7-2 | Tilt init | `bo.tilt_init: auto` = the 2-fold symmetry centre of the uncropped PACBED, gated on z, edge distance and prominence |
| R7-3 | Tilt range | Not capped at abTEM's ~1 degree (17.5 mrad) paraxial warning. Session defaults +-50 mrad outer and fallback; round 7 reached -34 mrad and PtyRAD supported it |
| R7-4 | Coarse scans | Datasets scanned coarser than 1 A are excluded from BOTT surveys and PtyRAD (`scan_step_A`, `--max-step-A`). The 2026-09-09 4 A datasets 1841, 1842, 1844 were renamed `*_step4A.hdf5` |
| R7-5 | Test set of 2026-09-09 | The 29 specimen datasets at 0.5 A: they are the ones PtyRAD can cross-check |
| R7-6 | In-plane angle | One single-crystal specimen: theta is constant over the session (BOTT 93.8-95.0 deg). PtyRAD's 004 angle is 0.4-1.0 deg lower where it works, probably the small scan rotation between the scan and diffraction frames |

## Round 8 (done 2026-12-09, branch chl-dev-s8-init): initial guesses and efficient settings

Goal (user, 2026-12-09): find good initialisation methods and efficient settings. Runs stay targeted: methods are
tested on synthetic / frozen-phonon patterns and on a validation subset; the session-wide re-runs are round 9.
Each item: failing test or a measurement first, then the change; numbers in the round-8 report.

Validation subset (failure modes of round 7):

| Dataset | Why it is in the subset |
|---|---|
| 1758 | thin (223 A), passes every check: the control |
| 1816 | wide tilt (-25 mrad), outside the +-17 mrad fallback |
| 1835 | 2-fold estimate rejected by the gate yet right to 0.3 mrad |
| 1857 | BOTT at the 1000 A bound; PtyRAD FWHM reaches the top surface |
| 1858 | thick (737 A), loss 1.7, PtyRAD FWHM reaches the top surface |
| 1910 | 503 A, lean readout -2.7 mrad with no visible lean |

### Tilt initial guess

1. **Overlay first.** On the (sim - exp) difference maps of all 29 datasets, mark the BOTT tilt and the 2-fold
   symmetry estimate, and see how both track the red (sim brighter) spot inside the BF disk.
2. **The zone-axis spot.** If it tracks the zone axis: (a) a detector for it in the experimental pattern alone, as a
   tilt initialisation, compared with the 2-fold centre; (b) how its contrast depends on thickness and tilt
   (frozen-phonon curves of item 5).
3. **BF / DF split.** The convergence angle splits the pattern into the BF disk and the dark field. The 2-fold method
   works on the BF interior. For large mistilts, where the zone axis falls outside the BF disk, do the complement:
   mask the BF disk and use the DF Kikuchi pattern, either with the same 2-fold autocorrelation or with line
   detection of the Kikuchi bands and their crossing (the zone axis). Validate on the wide-tilt datasets (1744,
   1814-1822, 1846-1848) against the round-7 BOTT tilts, and on frozen-phonon patterns at 20-40 mrad.
4. **Gate and robustness.** Re-derive the acceptance gate (1835 rejected though right; 1804-1808 accepted though
   2.5-3.4 mrad off) and the 2-fold robustness to strong excess lines; combine BF and DF estimates.
5. **Large tilts.** +-50 mrad bounds: measure the paraxial tilted-propagator error at 20-50 mrad against a reference.

### Thickness initial guess

6. **Integrated BF intensity against thickness.** I_BF(t) / I_vacuum at tilts 0, 5, 10, 15, 20, 25 mrad (plus 30
   and 40, and a second tilt direction at 10 and 20, for the estimators), static and with frozen phonons (20
   configurations, sigma 0.1 A, every exit plane to 1200 A): is it a usable thickness guess, and in which tilt
   regime? Compare the experimental I_BF / I_vacuum (dose-interpolated vacuum) with the round-7 BOTT thickness.
   It also sets a data-driven t_max (1857 never searched above 1000 A).

### PtyRAD initialisation (PtyRAD is the arbiter of BOTT, so its reconstructions must be trusted first)

7. **Depth.** Object depth = 1.2 x BOTT thickness + 50 A.
8. **C10.** Estimate the defocus per dataset with fast-acbf (tcBF, ~/workspace/ptyrad_work, `preparation/acbf.py`)
   instead of the fixed C10 = 40 A of round 7. How tcBF/acBF behaves with a large crystal tilt is unclear (probably
   absorbed into C12); confirm with a simulated 4D-STEM data set of known defocus and tilt.
9. **obj_z_recenter.** On from iteration 50 in round 7 (max_shift 1); test an earlier start.
10. **Targeted reconstructions** on the validation subset with 7-9, to test the new initial values.
11. **Readouts (theta 004, lean): skipped** until the reconstructions are known to be good.

### Efficient settings

12. **Window mode.** Expected to be worth it almost always for the accuracy needed, with a large speed-up. Find the
    best window size on the validation subset (loss, optimum, speed against the exact cupy engine), then use it.

### Round-8 outcome (report: docs/reports/2026-12-09-bott-round8-report/)

- 1-2: the red spot is the zone axis (24/29 within 4 mrad of BOTT). It is channelling-enhanced TDS absorption:
  absent in static patterns; dip magnitude 2.3 / 3.5 / 5.7 / 7.9 % at 200 / 400 / 800 / 1200 A with phonons, and
  visible in the experimental pattern alone below ~25 mrad. `bf_dip` reads it (info key `dip`, was `depth`).
- 3-4: `df_twofold` (DF only) works where the TDS Kikuchi bands are strong; `df_lines` is weak. The seed is
  `bf_dip` and `df_twofold` agreeing to 3 mrad (sim 24/24 right; data 19/29 seeded, all within 3.3 mrad of BOTT).
  Otherwise screen the candidates by the windowed loss; a screened loss far above the session's values means
  fall back to a wide search. 1804-1808: BOTT's loss prefers its tilt by 1.5-6.6 %; the estimators sit
  2.5-3.4 mrad away; the TDS-free model is biased by only 0.4 mrad (other direction). Open.
- 5: paraxial propagator error <= 0.6 % at 50 mrad, 1000 A; tilt bias <= 0.03 mrad. +-50 mrad is safe.
- 6: I_BF(28)/vacuum + one session offset (0.019 +- 0.005) gives thickness to 56 A rms (17 %). 1857: I_BF says
  ~820 A, BOTT's exact profile runs to 1300 A.
- 7-10: depth 1.2 t + 50 A contains the object (thin datasets, 100 iterations). tcBF C10 is the mid-plane only
  below ~150 A; thicker crystals give a comb of peaks (+-50-110 A at 250 A). PtyRAD batch via grad_accumulation.
- 12: window_px >= 0.75 t_max [A] at dx 0.10 A: 256 px exact to ~340 A (9x), 384 px to ~510 A (3.9x).
- Framing (user, 2026-12-09): the estimators are rough solvers that only seed the BO. BOTT with wide bounds and
  budget is the general solver: the round-7 wide pass found -20 to -34 mrad with no init, and its tilt has the lowest
  loss of every start tried. A seed must save evaluations, never shrink the bounds onto a wrong basin.
- tcBF/acBF assume a weak-phase object: trustworthy C10 to ~10 nm, biased (but bracketing) at ~20-25 nm. Expected.
- PtyRAD (user, 2026-12-09): no new runs in round 8. The round-8 runs look worse than round 7 on thin datasets (64 x 64
  sub-scan at batch 128 = 32 updates per iteration vs 128 in round 7); the probe start has no C12 / C21 / C23; thick
  crystals need the larger window. Tuning before PtyRAD can arbitrate.

Deferred (backlog; revised 2026-12-09): the BOTT / PtyRAD thickness gap (frozen phonons, intensity outside the detector); treated as
a systematic bias until then.

## Round 9 (planned, revised 2026-12-09): refine and redo the BOTT pipeline on the experimental data (questions 1-3)

Goal (user, 2026-12-09): optimise on the experimental data now. Put the round-8 initialisation into BOTT, re-fit the
session and give a new set of estimates, recording start, result and the distance between them. Full simulation
evaluation is deferred (backlog). No PtyRAD runs.

1. **Implement the round-8 rule in `bo`.** A `bo.tilt_init` mode: BF & DF agree to 3 mrad -> bounds +-6 mrad about
   their mean; else refine the candidates on a +-3 mrad grid with the 256 px window and seed at the best one;
   screened loss > 2.0 -> the wide +-50 mrad search. Thickness bounds and t_max from I_BF with the session offset
   (t_max >= 1.6 x the estimate). window_px = 64 ceil(0.75 t_max / 64), one exact thickness profile at the optimum.
   Round 7 behaviour stays available.
2. **Re-fit all 29 test datasets** from the new starts: the new set of estimates. Per dataset: the start (method,
   value, bounds), the BOTT result, the start -> result distance, the evaluations used, and the change from round 7.
3. **Exploratory: how the PACBED changes with tilt, thickness and aberrations (C10, C12, C21, C23).** Simulated
   patterns on grids of each parameter around session values: which features each one moves (disk interior, edge,
   dip, Kikuchi bands), how strongly against the loss, and which pairs trade off (tilt against C21 coma, thickness
   against C10). It tells whether the aberrations belong in the BO and bears on the 1804-1808 offset.
4. **Open BOTT cases.** 1806 with theta and the probe aberrations free (the 1804-1808 offset); 1818 (zone axis beyond
   the disk: search outward along the dip direction); 1857 with t_max from I_BF; 1744 (108 A); the region-dependent
   loss (every dataset after 18:55 has loss 1.3-1.7 against 0.5-0.9 before; check whether it survives the re-fit).

### Round 9 findings so far (2026-12-09, branch chl-dev-s9-expfit)

- **Item 1 done.** `bo.tilt_init: bfdf` (seed / screen / wide), `bo.thickness_init: ibf`, `simulation.window_px: auto`,
  exact full-canvas polish (`bo.polish_exact`). The survey (`session_20260909_r9`) runs from the new starts.
- **Aberrations do not belong in BOTT's model.** The position-averaged PACBED of a periodic crystal does not depend
  on the probe aberrations: PACBED(k) = sum_g |A(k-g)|^2 |T_g(k-g)|^2, the cross terms average out over a unit cell.
  Exact engine, 250 and 500 A: C10 +-200, C12 200, C21 and C23 4000 A all change the loss by < 1e-6. A single probe
  position (the control) moves by 400-600, a 0.25 mrad tilt step by 4-5. With frozen phonons each configuration breaks
  the unit-cell symmetry: 4 configurations leave 0.007-0.027 (more than a 0.25 mrad tilt step), 16 leave 4.0-5.2x less,
  i.e. averaging noise that falls as 1/n. Aberrations cannot explain the 1804-1808 offset; the "1806 with the
  aberrations free" case is moot.
- **Tilt-thickness coupling grows with thickness.** Thickness profiled, a 2 mrad tilt error shifts the best thickness
  by <= 18 A at 250 A but by up to -160 A at 500 A (tilt_x is ~2.5x more sensitive than tilt_y).
- **Detector blur (decision R9-1).** The simulated pattern is resampled onto the detector grid and then blurred; sigma
  is in detector pixels (the crop does not rebin). Two terms: `sigma_detector`, the PSF, fitted once against the
  full-canvas simulation (0.68 px on 1758), and `sigma_window`, the window engine's own blur from its coarser k-grid
  (sigma_applied^2 + sigma_window^2 = sigma_detector^2; ~0.35 x its k-step in detector px). The window engine applies
  its own fit. Rejected after benchmarking (`scripts/synthetic/bench_detect_pad.py`, 1758 at 219 A): zero-padding the
  window's exit waves (worse fits, 2.6-7x slower: the window wave is periodic, padding adds edge ringing) and applying
  sigma_detector to the window engines (15-20 % more model error, tilt_x biased -0.50 / -0.25 mrad at 128 / 192 px).
- **Window floor raised to 192 px** (`bott/initial_guess.window_px(min_px=192)`). A 128 px window (12.8 A) also cuts
  the vacuum probe's tails: loss 0.37 against the full canvas at 219 A, against 0.11 at 192 px.
- **Item 2 done: the survey from the new starts (`session_20260909_r9`, 29/29 rc 0;
  `scripts/survey/round9_table.py`).** Every dataset reproduces round 7's tilt within 0.67 mrad (25/29 within
  0.25 mrad); thickness identical except 1744 / 1758 (-4 A), 1847 (+4 A) and 1857 / 1858 (at the top of the I_BF range).
  Modes: seeded 19, screened 6, wide fallback 4 (1818, 1846, 1847, 1848). Start -> result: seeded 0.09-3.35 mrad
  (1804-1808 ~2.5-3.4, the known offset), screened 0.57-3.83, wide 6-26. Evaluations to converge (0.25 mrad, 0.01
  loss): seeded median ~19; screened 15-33 against round 7's 39-80, but the screen itself costs 75-100 profile
  evaluations (45-60 min on a thick dataset, no progress output before f21755e); wide 63-84 against 40-67 (the
  fallback seeds at a bad candidate).
- **The static model fails on the thick datasets; frozen phonons fix it.** Every dataset after 18:55 (1857-1910)
  has static loss 1.3-2.0, and 1857 / 1858 run to any upper bound (1857 static to 2400 A: the loss falls monotonically
  to 1.60). Thickness profiles with 4 phonon configurations (sigma 0.076 A) at the static tilts
  (`scripts/synthetic/thickness_profile_phonons.py`): clear minima, loss 1.6-5x lower (1857 2.00 -> 0.40 at 1840 A).
  Thin datasets (<= ~420 A): phonon thickness 2-9 % above static, loss 5-32 % lower. Most of round 7's
  region-dependent loss is therefore the static model: with phonons the thick datasets reach 0.34-0.94 against 0.48-0.72
  for the thin ones; 1901, 1903 and 1908 stay at 0.79-0.93 (open).
- **Thick datasets have two thickness branches** with phonons, ~650-820 A and ~1260-1850 A, often within 0.01-0.1 in
  loss. Per-branch phonon BO fits (thin [400, 1000] A, thick [1000, 2400] A; 4 configurations, tilt +-2 mrad,
  `session_20260909_r9_phonon_branch`) decide the branch per dataset; margins below ~0.03 are compared on the same
  configurations (`scripts/synthetic/phonon_branch_compare.py`), since configurations drawn for different t_max
  differ by the configuration noise. **Results (what the pattern fit prefers, not the settled thickness):** thick branch, clear, on 1857, 1858, 1859, 1905, 1907, 1908
  (1394-1851 A, margins 0.08-0.46); thick, weak, on 1901 and 1903 (~1480 A against ~660 A; paired over 8 seeds x 2
  shared configurations: -0.008 +- 0.004 and -0.011 +- 0.004, 2.1 and 2.8 sigma); thin on 1910
  (634 A, by 0.32). Best-branch loss 0.34-0.92 against static 1.3-2.0. The phonon fits move the tilt 0.1-1.5 mrad from
  the static fit (1907, 1908 ~1.4-1.5), so the branch decision needs the tilt refitted per branch: a +-0.5 mrad tilt
  grid picked the wrong branch for 1908.
- **Beam-intensity thickness check** (user, 2026-12-09). Fraction of the beam on the whole 128 x 128 detector against
  the drift-corrected vacuum, on a zero-tilt Si [110] simulation to 200 nm (8 phonon configurations, dx 0.04 A, mask
  164 mrad, detector corner 92 mrad; `scripts/synthetic/pacbed_stack.py`, `transmitted_fraction_curves.py`,
  `scripts/analysis/plot_square_fraction.py`). 1.4 % of the beam per 100 nm; +-0.33 % (+-24 nm) per dataset. Thick
  datasets read 64-130 nm (1857 130; jointly with the pattern fit ~150-160), all below the thick branch by 1.5-3.2
  sigma. Own tilt against zero tilt: <= 0.054 % of the beam. Not converged in dx (finer reads thinner).
  - An amorphous layer from the FIB is not modelled. It reads as extra thickness (~1.5 nm per nm, single-scattering
    estimate), so it moves the intensity further from the thick branch; its effect on the pattern fit is untested.
  - This replaces the 40-60 mrad ring result (450-770 A), which was over-read: the ring was chosen after other
    radii, and its 0.83 % offset is unexplained. BOTT's fit uses only +-40 mrad, so the ring excess cannot bias it.
  - **Working split (user):** PtyRAD is expected to work below ~80 nm, which holds for the 20 thin datasets (round 10).
    1907, 1908, 1910 are borderline; 1857, 1858, 1859, 1901, 1903, 1905 are probably above.
- **The I_BF range** (calibrated on static thicknesses) covers 300-1080 A on 1859-1910 and so excludes the thick
  branch; recalibrate against phonon thicknesses (backlog).
- **Memory:** 4 phonon configurations on the full canvas at 2400 A need ~27 GB (8 do not fit in 32 GB).

## Round 10 (runs done 2026-12-11, revised by the user 2026-12-09): PtyRAD on the 20 thin datasets (question 4)

Branch `chl-dev-s10-ptyrad`. Datasets: 1744, 1758, 1804, 1806, 1807, 1808, 1810, 1811, 1814, 1816, 1817, 1818, 1819,
1820, 1822, 1835, 1837, 1846, 1847, 1848. One reconstruction each, the same settings for all:

| Setting | Value |
|---|---|
| Object | 50 nm total, 1 nm slices (50 layers), uniform |
| Tilt | the round-9 BOTT tilt of each dataset (`r9_table.json`), fixed |
| Probe start | fast-acbf aberrations (C10, C12, C21, C23); fits exist for 1758, 1806, 1816, 1835, 16 to run |
| C10 | fast-acbf C10_midplane, at the middle of the 50 nm box (PtyRAD v2 `reference_plane: mid`; v1: C10_mid - 250 A at the entrance) |
| Scan, batch | 64 x 64 sub-scan, batch 16 (256 updates per iteration) |
| Iterations | 200 |
| Object learning rate | 1e-3 (amplitude and phase; was 5e-4) |

- Not specified, kept from round 8: probe lr 1e-4, position lr 5e-4, constraints. Params: `scripts/survey/make_ptyrad_r10.py`.
- Window (user, 2026-12-10): simu_Npix 384 for all 20 first. Rule: the probe at the bottom slice should fill at most 70 %
  of the window. The tilted propagator walks the probe sideways by depth x tan(tilt); on a simulated Si crystal 384 px
  holds >= 99 % of the beam on 17 datasets, 98.6 % on 1819, 96.2 % on 1820, 92.1 % on 1818.
- Second pass (user, 2026-12-10), after the 384 px runs: re-run the datasets whose window is too tight, and cut the object
  depth where the reconstruction shows clear vacuum (a shorter box also shortens the walk).
- Second pass as run: 1816, 1817, 1819, 1820, 1822, 1846, 1847, 1848 at 512 px, 1818 at 576 px (50 nm box kept). No further
  runs (user, 2026-12-10).
- **For the report (user, 2026-12-10):**
  - The tilt correction only removes the shift between slices. Within a slice the columns still shear by dz x tan(tilt):
    0.10 A at 10 mrad and 0.34 A at 34 mrad for 10 A slices (pixel 0.15 A). Tilts above ~10 mrad (13 of the 20) need finer
    slices for a better reconstruction.
  - Some boxes may be too short, or the object needs shifting: on 1820 and 1822 the columns reach the top surface (~25 % of
    the peak there) while the bottom ~100 A is empty.
  - How obj_z_recenter fires (checked): once per iteration from 50, no end; shift = half the distance from the box centre to
    the centre of mass of the brightest 5 % of voxels, at most 1 slice. On 1820 and 1822 that centre is already mid-box,
    so it does nothing and the columns stay at the top; they were there before it started. Elsewhere it mainly moved
    1804, 1816, 1817, 1818, 1819.
  - It moves the probe back with an untilted propagator, so at a tilt each shift also displaces the probe sideways by
    shift x tan(tilt): a 1-slice shift changes the patterns by 16-17 % at 21-29 mrad, 4-5 % with the tilt included
    (`scripts/analysis/ptyrad_z_recenter_check.py`). This is the loss jump at iteration 50 on 1816-1819 (3-6 %).
- **Refinement (user, 2026-12-11), done:** 50 iterations from the checkpoints at half of all learning rates (at the full rates the
  loss rises): 1816, 1817, 1819 with 5 A slices; 1820, 1822 with 10 empty slices on top (60 nm box), because no
  obj_z_recenter percentile moves them.
- **Outcome:** report `docs/reports/2026-12-11-bott-round10-report/`. Open: 1806 at a y tilt of -4.3 mrad (is BOTT's tilt off?);
  1744; 1758 with the round-7 probe (ring-shaped columns); a taller box for 1818; a half-rate final stage for the rest.
- Known limit: tcBF C10 is reliable to ~10 nm and ambiguous by +-50-110 A at 25 nm.
- Frozen phonons stay opt-in (off by default) and are not used in round 10.
- No EELS plan. The nine thick datasets are set aside.

## Round 11 (planned, user 2026-12-11): PtyRAD on simulated Si [110] at known tilts

A simple quanpty simulation at tilts of 0 to 35 mrad, at conditions matching the experiment, reconstructed with PtyRAD at
the true tilt. Conditions: 300 kV, 30 mrad, 0.5 A scan step, 64 x 64, 128 px detector, dk 0.0519 1/A. It estimates:

- [ ] the degradation from the shear inside a slice (10 A slices; compare with the zero-tilt case)
- [ ] the depth resolution
- [ ] the accuracy of our thickness and lean readouts

To settle before running: the thickness(es), the tilt steps and directions, dose noise.

## Round 12 (planned, user 2026-12-11): keep refining the PtyRAD reconstructions

1816-1822 show atom columns at 21-34 mrad (1816, 1820, 1822 resolved), so all 20 datasets are very likely reconstructable
with proper params. Levers: probe start, depth alignment, thinner slices, corrected tilt. The per-dataset candidates
are in round 10's outcome.

## Backlog (not scheduled)

- BOTT: the thickness-branch decision inside the fit; a test fit with an amorphous surface layer; a coarse first pass
  for the candidate screen; the wide fallback seeded at its best grid point; I_BF recalibrated on phonon thicknesses.
- BOTT on simulated patterns of known tilt and thickness (success rate, error, evaluations to converge).
- Question 4: reconstruct at the BOTT values and at perturbed ones (tilt +-2-3 mrad, thickness +-20 %).
- PtyRAD: the bottom-of-box phase band (1816, 1910); the depth profile that depends on the C10 start (1857, 1910);
  readouts (theta 004, lean) and the re-run check.
- The BOTT / PtyRAD thickness gap; the cause of the I_BF offset; the tcBF behaviour at 500 A.
