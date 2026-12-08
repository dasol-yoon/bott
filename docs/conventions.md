# BOTT conventions: diffraction frame, tilt, in-plane rotation

BOTT uses the convention of quanpty and PtyRAD, everywhere, with no switches. The tilts and the in-plane rotation
it reports can be passed to PtyRAD as they are.

## Diffraction patterns

* Arrays are `(..., ky, kx)` and are displayed with `imshow(origin="upper")`: the row index is ky (down on the
  screen) and the column index is kx (right).
* abTEM returns `(..., kx, ky)`. `bott.conventions.abtem_to_yx` swaps the last two axes, and nothing else in BOTT
  touches abTEM's axis order.
* Experimental data are used in the raw detector frame. For the Andromeda Si data set, that frame is PtyRAD's
  frame too: the MEP reconstruction used no `meas_flipT`, no permutation and no scan affine. `experiment.preprocess.flip`
  exists for data sets that need it (`none | ud | lr | transpose | rot180 | antitranspose`).
* The optical axis is the centre of the specimen pattern's own bright-field disk. It is found by a circle fitted to
  the disk edge (`bf_disk_edge`), not taken from the vacuum reference: the Si 1758 disk sits 0.31 px further along
  +col than the 1750 vacuum disk.

## Tilt

`(tilt_y, tilt_x)` in mrad is the **PtyRAD object (crystal) tilt** in the detector frame.

* abTEM's `Probe(tilt=...)` takes `(x, y)` and has the opposite sign, so BOTT passes `(-tilt_x, -tilt_y)`
  (`object_tilt_to_abtem`). This is the same as quanpty's `_ptyrad_tilt_to_abtem`.
* Measured: a +3 mrad tilt_y moves the PACBED contrast by +2.4 mrad along +row, and a +3 mrad tilt_x moves it
  by +1.8 mrad along +col. The negative tilts mirror this. The magnitudes differ because the Kikuchi-like features
  of Si [110] are anisotropic.

## In-plane rotation theta

* theta > 0 turns the crystal **counter-clockwise as displayed**. In `(row, col)` components it is the matrix
  `R(theta) = [[cos, -sin], [sin, cos]]`, the same sense as `scipy.ndimage.rotate(img, +theta)`.
* The upright crystal is the CIF as given: for `data/si/Si_110.cif`, x = +col is [001], y = +row is [1-10], and z
  (the beam) is [110]. theta is therefore the angle of [001], counter-clockwise from +col.
* The forward model never rotates atoms. It simulates the upright crystal with the tilt rotated into the crystal
  frame, `tau_C = R(-theta) tau_D`, and then turns the pattern by `+theta` in the same interpolation that crops and
  resamples it onto the detector: `P_D(k) = P_C(R(-theta) k)`.
* theta is periodic with 360 deg / n, where n is the order of the rotation axis along the beam. n comes from the CIF
  via spglib (`specimen.rotation_symmetry_order: auto`; Si [110] gives n = 2). Screw axes are not counted.

## Legacy mapping

Results from before the refactor (abTEM beam tilt, untransposed arrays) map exactly as follows:
`old_sim(t, tx, ty).T == new_sim(t, tilt_y = -ty, tilt_x = -tx)` (`legacy_to_new`; tested on the golden set).

## Evidence

| check | result | where |
|---|---|---|
| legacy mapping exact | rtol 2e-4 on 3 golden points | `tests/test_simulation.py::test_legacy_mapping_is_exact` |
| tilt sign and axes | +tilt_y -> +row, +tilt_x -> +col | `tests/test_simulation.py`, figure row 1 |
| theta: pattern rotation == rotated atoms | rel. L1 0.97 % (wrong sign 2.15 %), 1-corr 6e-4 vs 1e-2 | `tests/test_rotation_equivalence.py`, figure row 2 |
| cross-simulator (quanpty, theta 35, tilt (1.2, -2.1), 199.7 A) | loss 0.093; theta -> -theta 0.71, tilt -> -tilt 0.33, axes swapped 0.34 | figure row 3 |
| PtyRAD reconstruction of BOTT 4D data (theta 35) | lattice [001] at 34.96 deg, FWHM thickness 200 A (input 201.6 A) | `scripts/calibrate/mep_reference.py` |
| experiment frame | MEP object [001] at 93.4 deg; the PACBED is used unflipped | figure row 4 |

Figure: `docs/reports/figures/conventions.png` (`scripts/analysis/convention_figure.py`).
