"""
Converts a quaternion representation of a rotation
into angle-axis rotation parameters.

Syntax:

    rot_axis, rot_angle = qter2anax(q)

Parameters:

    q         - quaternion, a dict with four keys 'u', 'i',
                'j', 'k' giving the four components of the
                quaternion

Outputs:

    rot_axis  - cartesian direction vector as a 1D array
                with three real elements

    rot_angle - rotation angle in radians

Translated from qter2anax.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=qter2anax.m

"""

from __future__ import annotations

import numpy as np


def qter2anax(q: dict[str, float]) -> tuple[np.ndarray, float]:
    """Converts a quaternion into angle-axis rotation parameters.
    Returns (rot_axis, rot_angle)."""

    # Check consistency
    _grumble(q)

    # Normalize the quaternion
    qnorm = np.linalg.norm([q['u'], q['i'], q['j'], q['k']])
    qu = q['u'] / qnorm
    qi = q['i'] / qnorm
    qj = q['j'] / qnorm
    qk = q['k'] / qnorm

    # Compute the vector part norm
    vec_norm = np.linalg.norm([qi, qj, qk])

    # Compute the angle and the axis
    if vec_norm == 0:
        rot_angle = 0.0
        rot_axis = np.array([0.0, 0.0, 1.0])
    else:
        rot_angle = 2 * np.arctan2(vec_norm, qu)
        rot_axis = np.array([qi, qj, qk]) / vec_norm

    return rot_axis, rot_angle


def _grumble(q: dict[str, float]) -> None:
    """Input validation for qter2anax."""
    if not isinstance(q, dict):
        raise ValueError('quaternion data structure must contain u, i, j, and k fields.')
    if not all(k in q for k in ('u', 'i', 'j', 'k')):
        raise ValueError('quaternion data structure must contain u, i, j, and k fields.')
    if not np.isreal([q['u'], q['i'], q['j'], q['k']]).all():
        raise ValueError('quaternion elements must be real.')
