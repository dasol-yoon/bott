# 2026-09-09 session: datasets scanned at 4 A (excluded)

1841, 1842 and 1844 were acquired with a 4.0 A scan step over a 607 A field (py4DSTEM `R_pixel_size` 4.0022 A),
under the same file-name pattern (`..._14.5Mx_df10.hdf5`) as the 0.5 A datasets. On altas they were renamed
`..._14.5Mx_df10_step4A.hdf5` (both `raw/` and `fix/`) on 2026-12-08, and are excluded from the BOTT survey and
from PtyRAD (`make_session_configs.py` and `session_followup.py ptyrad` skip datasets coarser than `--max-step-A`).

These configs were used in round 7 and point at the old file names. Kept for provenance pending removal sign-off.
Run outputs moved on altas to `~/bott-runs/results/_excluded_step4A/` and `~/bott-runs/ptyrad/_excluded_step4A/`.
