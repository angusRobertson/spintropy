"""
Converts angle-axis rotation parameters to a direction
cosine matrix in the active convention, matching the one
used by euler2dcm function. Angle should be in radians,
axis is normalized by the function. Syntax:

    dcm = anax2dcm(rot_axis, rot_angle)

Parameters:

    rot_axis  - cartesian direction vector given as an array
                with three real elements

    rot_angle - rotation angle in radians

Outputs:

    dcm       - directional cosine matrix (3x3 ndarray)

Note: the resulting rotation matrix is to be used as follows:

        v = R @ v        (for 3x1 vectors)
        A = R @ A @ R.T  (for 3x3 interaction tensors)

Note: Matlab's Aerospace Toolbox quat2dcm() returns the
      transpose of this matrix for the same rotation.

Translated from anax2dcm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=anax2dcm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def anax2dcm(rot_axis: list | np.ndarray, rot_angle: int | float | np.integer | np.floating) -> np.ndarray:
    """Converts angle-axis rotation parameters to a directional
    cosine matrix."""

    # Check consistency
    _grumble(rot_axis, rot_angle)

    # Normalize the axis
    rot_axis = np.asarray(rot_axis, dtype=float).ravel()
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    # Build the skew-symmetric cross-product matrix
    K = np.array([[0, -rot_axis[2], rot_axis[1]], [rot_axis[2], 0, -rot_axis[0]], [-rot_axis[1], rot_axis[0], 0]])

    # Compute the DCM using Rodrigues' rotation formula
    dcm = np.eye(3) + np.sin(rot_angle) * K + (1 - np.cos(rot_angle)) * (np.outer(rot_axis, rot_axis) - np.eye(3))

    return dcm


def _grumble(rot_axis: list | np.ndarray, rot_angle: int | float | np.integer | np.floating) -> None:
    """Input validation for anax2dcm."""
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
