# Data provenance

## `si/`: Si [110], AWS JJ02, 2026-09-09 (300 kV, 30 mrad, 14.5 Mx, EMPAD 128²)

| File | What | How produced |
|---|---|---|
| `1758_PACBED.tif` | PACBED of scan 1758 (sample) | mean over all 128×128 probe positions of `1758_300kv_30mrad_300mm_14.5Mx_df10.hdf5` (`/datacube_root/datacube/data`). Verified 2026-12-08: identical orientation to the raw 4D mean (corr 0.99976; no flip or transpose) |
| `1750_vac_PACBED.tif` | vacuum PACBED of scan 1750 | same, from `1750_300kv_30mrad_300mm_14.5Mx_df10_vacuum.hdf5` (corr 0.99993) |
| `ibf_curves_si110_300kV_30mrad.npz` | I_BF(r)/I_incident against thickness (0–1200 Å, every exit plane) at tilt magnitudes 0–40 mrad (direction A), r = 20–35 mrad; frozen phonons (20 configurations, σ 0.1 Å, mean) and static | round 8: `scripts/synthetic/bf_thickness_curves.py` (Si [110], θ 94°, dx 0.068 Å), packed by `scripts/synthetic/make_ibf_table.py`; read by `bott/initial_guess.py` |
| `Si_110.cif` | periodic Si [110] orthorhombic cell (x ∥ [001], y ∥ [1-10], z ∥ [110]; a = 5.431 Å) | generated with ASE by `scripts/calibrate/make_si110_cell.py` (Stage 3) |
| `legacy/A_*`, `legacy/B_*` | offline-rotated (scipy −8°) and cropped copies (80², 112²) | retired: superseded by the raw files + in-plane rotation θ in the forward model |
| `legacy/one_layer_Si_110_77A.cif` | old 77 Å supercell | retired: 2.20 Å seam in x (1.367 Å elsewhere), 3 % low density; used only by the Stage 0 golden files |

The raw 4D files live outside the repo (≈ 1 GB each). The source is
`altas:/home/fs01/cl2696/workspace/+data/20260909_CHL_Andromeda_AWS_JJ02/fix/`, and the working copy is on local
NVMe under `~/scratch/bott-data/raw4d/`. Configs reference them by absolute path. The MEP reconstruction used as
the reference is `ptyrad_work/output/bott/Si_1758/20260910_full_N16384_dp128_random128_p6_1obj_30slice_dz10/`.

## `legacy/`: out-of-scope experiments (STO, GaO, HfO₂); used only by the archived runners

`STO28nm_1_1.5mrad_mag.tiff`, `STO38nm_1.5_-1.5mrad_mag.tiff`, `SrTiO3.cif`, `260628_rot13_resized.tiff`,
`one_layer_beta_GaO.cif`, `gammaGa2O3_edited.cif`, `HfO2_Pca21.cif`, `pacbed_1_deadpix_rot_crop.tiff`,
`cropped_exp_pacbed_mag-2.tiff`. `SrTiO3.cif` is also a test fixture for symmetry detection (4-fold about [001]).
