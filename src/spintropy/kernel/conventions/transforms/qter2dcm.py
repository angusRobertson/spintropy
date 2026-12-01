"""
Converts a unit quaternion into a direction cosine
matrix in the active convention, matching the one used by
euler2dcm.

Syntax:

    dcm = qter2dcm(q)

Parameters:

    q   - dict with four scalar keys 'u', 'i', 'j', 'k' giving
          the four components of the quaternion; an array with
          one element counts as a scalar

Outputs:

    dcm - directional cosine matrix (3x3 ndarray)

Note: the resulting rotation matrix is to be used as follows:

        v = R @ v        (for 3x1 vectors)
        A = R @ A @ R.T  (for 3x3 interaction tensors)

Note: MATLAB's Aerospace Toolbox quat2dcm() returns the
      transpose of this matrix for the same quaternion.

Translated from qter2dcm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=qter2dcm.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
from jaxtyping import Float


def qter2dcm(q: dict[str, Any]) -> Float[np.ndarray, '3 3']:
    """Converts a unit quaternion into a direction cosine matrix."""

    # Check consistency
    _grumble(q)

    # Read each component as its one element
    qu, qi, qj, qk = (np.asarray(q[key]).ravel()[0] for key in ('u', 'i', 'j', 'k'))

    # Normalise the quaternion
    qnorm = np.linalg.norm([qu, qi, qj, qk])
    qu = qu / qnorm
    qi = qi / qnorm
    qj = qj / qnorm
    qk = qk / qnorm

    # Compute the DCM
    dcm = np.array(
        [
            [1 - 2 * (qj**2 + qk**2), 2 * (qi * qj - qu * qk), 2 * (qi * qk + qu * qj)],
            [2 * (qi * qj + qu * qk), 1 - 2 * (qi**2 + qk**2), 2 * (qj * qk - qu * qi)],
            [2 * (qi * qk - qu * qj), 2 * (qj * qk + qu * qi), 1 - 2 * (qi**2 + qj**2)],
        ]
    )

    return dcm


def _grumble(q: dict[str, Any]) -> None:
    """Input validation for qter2dcm."""
    if not isinstance(q, dict) or not all(key in q for key in ('u', 'i', 'j', 'k')):
        raise ValueError('quaternion data structure must contain u, i, j, and k fields.')
    for key in ('u', 'i', 'j', 'k'):
        value = np.asarray(q[key])
        if not np.issubdtype(value.dtype, np.number) or not np.isrealobj(value) or value.size != 1:
            raise ValueError('quaternion components must be real scalars.')
    if np.linalg.norm([np.asarray(q[key]).ravel()[0] for key in ('u', 'i', 'j', 'k')]) < np.sqrt(np.finfo(float).eps):
        raise ValueError('quaternion norm must be significantly non-zero.')
