"""
Converts a direction cosine matrix in the active
convention of euler2dcm into a unit quaternion.

Syntax:

    q = dcm2qter(dcm)

Parameters:

    dcm - directional cosine matrix, a 3x3 orthogonal
          matrix with unit determinant

Outputs:

    q   - dict with four scalar keys 'u', 'i', 'j', 'k'
          giving the four components of the quaternion,
          normalised to q['u'] greater than or equal
          to zero

Note: quaternions double-cover rotations; of the two candi-
      dates q and -q this function returns the one with the
      non-negative scalar part.

Translated from dcm2qter.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dcm2qter.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def dcm2qter(dcm: np.ndarray) -> dict[str, float]:
    """Converts a direction cosine matrix into a unit quaternion."""

    # Check consistency
    _grumble(dcm)

    # Shepperd invariants of the four candidate pivots
    piv = np.array(
        [
            1 + dcm[0, 0] + dcm[1, 1] + dcm[2, 2],
            1 + dcm[0, 0] - dcm[1, 1] - dcm[2, 2],
            1 - dcm[0, 0] + dcm[1, 1] - dcm[2, 2],
            1 - dcm[0, 0] - dcm[1, 1] + dcm[2, 2],
        ]
    )

    # Convert using the best-conditioned pivot
    best = int(np.argmax(piv))
    q: dict[str, float] = {}
    if best == 0:
        q['u'] = np.sqrt(piv[0]) / 2
        q['i'] = (dcm[2, 1] - dcm[1, 2]) / (4 * q['u'])
        q['j'] = (dcm[0, 2] - dcm[2, 0]) / (4 * q['u'])
        q['k'] = (dcm[1, 0] - dcm[0, 1]) / (4 * q['u'])
    elif best == 1:
        q['i'] = np.sqrt(piv[1]) / 2
        q['u'] = (dcm[2, 1] - dcm[1, 2]) / (4 * q['i'])
        q['j'] = (dcm[0, 1] + dcm[1, 0]) / (4 * q['i'])
        q['k'] = (dcm[0, 2] + dcm[2, 0]) / (4 * q['i'])
    elif best == 2:
        q['j'] = np.sqrt(piv[2]) / 2
        q['u'] = (dcm[0, 2] - dcm[2, 0]) / (4 * q['j'])
        q['i'] = (dcm[0, 1] + dcm[1, 0]) / (4 * q['j'])
        q['k'] = (dcm[1, 2] + dcm[2, 1]) / (4 * q['j'])
    else:
        q['k'] = np.sqrt(piv[3]) / 2
        q['u'] = (dcm[1, 0] - dcm[0, 1]) / (4 * q['k'])
        q['i'] = (dcm[0, 2] + dcm[2, 0]) / (4 * q['k'])
        q['j'] = (dcm[1, 2] + dcm[2, 1]) / (4 * q['k'])

    # Resolve the double cover towards a non-negative scalar part
    if q['u'] < 0:
        q['u'] = -q['u']
        q['i'] = -q['i']
        q['j'] = -q['j']
        q['k'] = -q['k']

    # Normalise the quaternion
    qnorm = np.linalg.norm([q['u'], q['i'], q['j'], q['k']])
    q['u'] = q['u'] / qnorm
    q['i'] = q['i'] / qnorm
    q['j'] = q['j'] / qnorm
    q['k'] = q['k'] / qnorm

    return q


def _grumble(dcm: np.ndarray) -> None:
    """Input validation for dcm2qter."""
    if not isinstance(dcm, np.ndarray) or not isnumeric(dcm) or not np.isrealobj(dcm) or dcm.shape != (3, 3):
        raise ValueError('dcm must be a real 3x3 matrix.')
    if np.linalg.norm(dcm.T @ dcm - np.eye(3), ord='fro') > 1e-6:
        raise ValueError('dcm must be an orthogonal matrix.')
    if abs(np.linalg.det(dcm) - 1) > 1e-6:
        raise ValueError('dcm must have a unit determinant.')
