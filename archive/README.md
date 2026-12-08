# Archive inventory

Nothing in `archive/` is imported, tested or maintained. Everything here is kept for provenance. Execution results
are from 2026-12-08 at commit `a270b95` (see `docs/reports/2026-12-08-bott-codebase-review.html`).

## `notebooks/` (outputs stripped in place on 2026-12-08; the originals with outputs are in git history)

| New name | Old path | Added / last commit (author) | Purpose | Status on 2026-12-08 |
|---|---|---|---|---|
| 2024-12-18_tilt-classicalBO-plot | archive/20241218-tilt_classicalBO-plot.ipynb | 2025-03-12 (chiahao3) | first classical-BO tilt plots | fails: `botorch.fit.fit_gpytorch_model` removed |
| 2025-01-05_tilt-compositeBO | archive/20250105-tilt_compositeBO.ipynb | 2025-03-12 (chiahao3) | composite BO prototype | fails: `fit_gpytorch_model` |
| 2025-01-06_tilt-compositeBO-diffFunc | archive/20250106-tilt_compositeBO-diffFunc.ipynb | 2025-03-12 (chiahao3) | composite BO, other test functions | fails: `fit_gpytorch_model` |
| 2025-02-21_tilt-compositeBO-patches-time-GPU | archive/20250221-…-Copy1.ipynb | 2025-03-12 (chiahao3) | patch timing on GPU | fails: `fit_gpytorch_model` |
| 2025-03-04_plot-objectives | archive/20250304-plot-objectives.ipynb | 2025-03-12 (chiahao3) | objective plots | fails: `fit_gpytorch_model` |
| 2025-03-10_simulate-series | archive/20250310_simulateSeries.ipynb | 2025-03-12 (chiahao3) | abTEM thickness/tilt series | fails: abTEM < 1.0 `storage=` |
| 2025-03-11_compositeBO-diffPatches-3var | archive/20250311-…-3var.ipynb | 2025-03-12 (chiahao3) | 3-variable composite BO | fails: `fit_gpytorch_model` |
| 2025-03-12_etc | archive/etc.ipynb | 2025-03-12 (chiahao3) | scratch | fails: Mac-only `/Users` path |
| 2025-03-12_test | archive/test.ipynb | 2025-03-12 (chiahao3) | scratch | fails: undefined `load` |
| 2025-03-14_compositeBO-clean | archive/20250314-compositeBO_cleanNotebook.ipynb | 2025-03-14 (dasol-yoon) | cleaned composite BO | fails: `fit_gpytorch_model` |
| 2025-03-14_simu-abtem | scripts/simu_abtem.ipynb | 2025-03-14 / 2025-04-09 (chiahao3) | abTEM simulation walkthrough | runs once `H:\workspace\bott` is replaced |
| 2025-04-10_figure-abtem-simulation-timing | scripts/figure_full_abTEM_simulation_timing.ipynb | 2025-04-10 / 2025-05-12 (dasol-yoon) | timing figure | runs with path fix; superseded by `scripts/bench/` |
| 2025-04-10_figure-potential-generation-timing | scripts/figure_potential_generation_timing.ipynb | 2025-04-10 (chiahao3) | timing figure | runs with path fix |
| 2025-04-10_gradient-descent-pytorch-multislice | scripts/gradient_descent_and_pytorch_multislice.ipynb | 2025-04-10 (chiahao3) | gradient-descent prototype | runs with path fix |
| 2025-04-12_runner-scratchpad | runner.ipynb | 2025-04-12 / 2026-02-11 (Poompol Buathong) | interactive runner | current API works; stops at a bare `break` cell |
| 2025-04-15_pb-test2 | archive/pb_test2.ipynb | 2025-04-15 (chiahao3) | scratch | fails: `fit_gpytorch_model` |
| 2025-04-15_wrapper | archive/wrapper.ipynb | 2025-04-15 (chiahao3) | wrapper prototype | fails: missing `metrics` module |
| 2025-05-01_plot-convergence | plot.ipynb | 2025-05-01 / 2025-05-22 (Poompol) | convergence plots | `IndexError` on current runs (hard-codes `n_init=2`); replaced by `scripts/analysis/plot_convergence.py` |
| 2025-05-06_test-checkpoints | test.ipynb | 2025-05-06 (Poompol) | checkpoint inspection | runs on current checkpoints |
| 2025-09-01_plot-domain-landscape | scripts/20250901-plot_domain.ipynb | 2025-09-03 (dasol-yoon) | loss landscape, domain tiles | needs an `./imgs/` library not in the repo; replaced by `scripts/analysis/landscape.py` |
| 2025-09-01_plot-square-landscape | scripts/20250901-plot_square_3plots.ipynb | 2025-09-03 (dasol-yoon) | loss landscape, square tiles | same as above |

## `runners/`: out of scope for the refactor, archived (not ported)

`STO38_runner.py`, `GaO_runner.py`, `HFO_runner.py`, `simulated_runner.py` (synthetic STO) and their SLURM files in
`runners/slurm/`. All four executed successfully on 2026-12-08 at `a270b95`. They import the pre-refactor modules
(`bott.physics_models`, `bott.problem`, `bott.optimization`), so check out `a270b95` to run them. Their data is in
`data/legacy/`.

## `pending_removal/`: verified broken or redundant, to be deleted after sign-off (Dasol, Poompol)

| File | Old path | Reason |
|---|---|---|
| STO28_runner.py, STO28.sub, submit-loop-STO28.sh | runner_file/, root | `TypeError: run_one_trial() got an unexpected keyword argument 'eps_bound'` |
| domain.py, run.sub | scripts/ | same `eps_bound` TypeError |
| submit.sub | root | calls `runner_file/runner.py`, which does not exist |
| simulated_notfix.sub, STO38_notfix.sub | root | differ from the kept `.sub` only in SLURM partition and exclude lists |
| bott_bott_syspath_shim__init__.py | bott/bott/__init__.py | `sys.path` shim used only by `run.sub`; replaced by `pip install -e .` |
| todos.txt | root | both items superseded (detector angle is validated by the config loader; intensity normalisation is explicit) |

## 2026-12-08: legacy modules

* `bott/physics_models.py`, `problem.py`, `optimization.py`, `utils.py`, `io.py` moved to `bott/legacy/`. Only the
  golden parity tests, `scripts/runners/` and `archive/runners/` import them. `bott/reduction.py` now holds the two
  mask helpers it used from `utils.py`.
* `bott/visualization.py` -> `archive/pending_removal/`: it imports `.metrics`, a module that does not exist, so it
  could not be imported before the refactor either.
