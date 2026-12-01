"""
Converts angle-axis rotation parameters into a
quaternion.

Syntax:

    q = anax2qter(rot_axis, rot_angle)

Parameters:

    rot_axis  - cartesian direction vector given as an array
                with three real elements

    rot_angle - rotation angle in radians

Outputs:

    q         - quaternion, a dict with four keys 'u', 'i',
                'j', 'k' giving the four components of the
                quaternion

Translated from anax2qter.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=anax2qter.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def anax2qter(rot_axis: list | np.ndarray, rot_angle: int | float | np.integer | np.floating) -> dict[str, float]:
    """Converts angle-axis rotation parameters into a quaternion."""

    # Check consistency
    _grumble(rot_axis, rot_angle)

    # Normalize the axis vector
    rot_axis = np.asarray(rot_axis, dtype=float).ravel()
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    # Compute the quaternion
    q = {}
    q['u'] = np.cos(rot_angle / 2)
    q['i'] = rot_axis[0] * np.sin(rot_angle / 2)
    q['j'] = rot_axis[1] * np.sin(rot_angle / 2)
    q['k'] = rot_axis[2] * np.sin(rot_angle / 2)

    return q


def _grumble(rot_axis: list | np.ndarray, rot_angle: int | float | np.integer | np.floating) -> None:
    """Input validation for anax2qter."""
    if not isinstance(rot_axis, (list, tuple, np.ndarray)) or not isnumeric(rot_axis):
        raise ValueError('both inputs must be numeric.')
    rot_axis = np.asarray(rot_axis)
    if not np.isrealobj(rot_axis):
        raise ValueError('both inputs must be real.')
    if rot_axis.size != 3:
        raise ValueError('direction vector must have three real elements.')
    if np.linalg.norm(np.ravel(rot_axis)) == 0:
        raise ValueError('direction vector must be non-zero.')
    if not isinstance(rot_angle, (int, float, np.integer, np.floating)) or not isnumeric(rot_angle):
        raise ValueError('both inputs must be numeric.')
    if np.iscomplex(rot_angle):
        raise ValueError('both inputs must be real.')
    if not np.isscalar(rot_angle):
        raise ValueError('rotation angle must be a real number.')
