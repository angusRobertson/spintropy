"""
Converts a unit quaternion in the active convention
into Euler angles (ZYZ active convention), matching euler2dcm.

Syntax:

    alpha, beta, gamma = qter2euler(q)

Parameters:

    q                  - dict with four keys 'u', 'i', 'j', 'k'
                         giving the four components of the qua-
                         ternion; each value may be a column
                         vector, in which case the conversion
                         is performed elementwise

Outputs:

    alpha, beta, gamma - Euler angles in radians (ZYZ active
                         convention), same shape as the quater-
                         nion component values

Note: Euler angles are not unique; the angles returned satisfy
      euler2dcm(alpha, beta, gamma) = qter2dcm(q) with beta in
      the [0, pi] interval.

Translated from qter2euler.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=qter2euler.m

"""

from __future__ import annotations

import numpy as np


def qter2euler(q: dict[str, float | np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts a unit quaternion into Euler angles (ZYZ active
    convention). Returns (alpha, beta, gamma)."""

    # Check consistency
    _grumble(q)

    # Normalise the quaternions
    qu = np.asarray(q['u'])
    qi = np.asarray(q['i'])
    qj = np.asarray(q['j'])
    qk = np.asarray(q['k'])
    qnorm = np.sqrt(qu**2 + qi**2 + qj**2 + qk**2)
    qu = qu / qnorm
    qi = qi / qnorm
    qj = qj / qnorm
    qk = qk / qnorm

    # Compute the angle sums and differences
    sum_ag = 2 * np.arctan2(qk, qu)
    dif_ga = 2 * np.arctan2(qi, qj)

    # Compute the Euler angles
    beta = 2 * np.arctan2(np.sqrt(qi**2 + qj**2), np.sqrt(qu**2 + qk**2))
    alpha = (sum_ag - dif_ga) / 2
    gamma = (sum_ag + dif_ga) / 2

    return alpha, beta, gamma


def _grumble(q: dict[str, float | np.ndarray]) -> None:
    """Input validation for qter2euler."""
    if not isinstance(q, dict) or not all(key in q for key in ('u', 'i', 'j', 'k')):
        raise ValueError('quaternion data structure must contain u, i, j, and k fields.')
    for key in ('u', 'i', 'j', 'k'):
        value = np.asarray(q[key])
        if (
            not np.issubdtype(value.dtype, np.number)
            or not np.isrealobj(value)
            or value.ndim > 2
            or (value.ndim == 2 and value.shape[1] != 1)
        ):
            raise ValueError('quaternion components must be real scalars or column vectors.')
    sizes = [np.asarray(q[key]).size for key in ('u', 'i', 'j', 'k')]
    if len(set(sizes)) != 1:
        raise ValueError('quaternion component fields must have the same number of elements.')
    norms = np.sqrt(
        np.asarray(q['u']) ** 2 + np.asarray(q['i']) ** 2 + np.asarray(q['j']) ** 2 + np.asarray(q['k']) ** 2
    )
    if np.any(norms < np.sqrt(np.finfo(float).eps)):
        raise ValueError('quaternion norms must be significantly non-zero.')
