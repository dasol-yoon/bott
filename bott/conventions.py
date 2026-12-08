"""The one diffraction / tilt / rotation convention used everywhere in BOTT (see docs/conventions.md).

It is the convention of quanpty and PtyRAD:

* Patterns are arrays ``(..., ky, kx)`` shown with ``imshow(origin='upper')``: row index = ky (down on screen),
  column index = kx. abTEM returns ``(..., kx, ky)``; :func:`abtem_to_yx` transposes the last two axes.
* Tilt ``(tilt_y, tilt_x)`` in mrad is the PtyRAD *object* (crystal) tilt. abTEM's ``Probe(tilt=...)`` is a beam
  tilt in ``(x, y)`` order, so the conversion is an axis swap plus a sign flip (quanpty ``_ptyrad_tilt_to_abtem``).
  Measured: +tilt_y moves PACBED contrast toward +row, +tilt_x toward +col.
* In-plane rotation ``theta`` (degrees) > 0 turns the crystal counter-clockwise as displayed. In ``(row, col)``
  components this is the standard matrix ``R(theta) = [[cos, -sin], [sin, cos]]``, the same sense as
  ``scipy.ndimage.rotate(img, +theta)``.
"""
import numpy as np


def object_tilt_to_abtem(tilt_y, tilt_x):
    """PtyRAD object tilt (tilt_y, tilt_x) [mrad] -> abTEM beam tilt (tilt_x_beam, tilt_y_beam) [mrad]."""
    return (-float(tilt_x), -float(tilt_y))


def abtem_to_yx(arr):
    """abTEM (..., kx, ky) array -> BOTT (..., ky, kx). Works for numpy and cupy arrays."""
    return arr.swapaxes(-1, -2)


def rotation_matrix(theta_deg):
    """R(theta) acting on (row, col) vectors; theta > 0 = counter-clockwise as displayed (row axis points down)."""
    t = np.deg2rad(theta_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def detector_to_crystal_tilt(tilt_y, tilt_x, theta_deg):
    """Tilt given in the detector frame -> tilt to apply to the upright crystal: tau_C = R(-theta) tau_D."""
    ty, tx = rotation_matrix(-theta_deg) @ np.array([tilt_y, tilt_x], dtype=float)
    return float(ty), float(tx)


def crystal_to_detector_tilt(tilt_y, tilt_x, theta_deg):
    """Inverse of :func:`detector_to_crystal_tilt`: tau_D = R(theta) tau_C."""
    ty, tx = rotation_matrix(theta_deg) @ np.array([tilt_y, tilt_x], dtype=float)
    return float(ty), float(tx)


def legacy_to_new(thickness, tilt_x_old, tilt_y_old):
    """Map a pre-refactor result (abTEM beam tilt, untransposed arrays) to the BOTT convention.

    old_sim(t, tx, ty).T == new_sim(t, tilt_y=-ty, tilt_x=-tx) exactly, so an old fit to image E is the new fit to
    E.T (``flip: transpose``) with ``tilt_y = -ty_old`` and ``tilt_x = -tx_old``.
    """
    return float(thickness), -float(tilt_y_old), -float(tilt_x_old)
