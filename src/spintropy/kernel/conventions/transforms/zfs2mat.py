"""
Converts D and E zero-field splitting parameters into a
spin interaction matrix.

Converts D and E zero-field splitting parameters described in
the abstract of (http://dx.doi.org/10.1063/1.1682294) into a
spin interaction matrix.

Syntax:

    M = zfs2mat(D, E, alp, bet, gam)

Parameters:

    D, E - real scalar parameters, Hz

    alp  - alpha Euler angle in radians

    bet  - beta Euler angle in radians

    gam  - gamma Euler angle in radians

Outputs:

    M    - symmetric 3x3 matrix, Hz

Translated from zfs2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zfs2mat.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, euler2dcm, isnumeric


@add_citation('Poole1974', 'Zero-field splitting parameter convention')
def zfs2mat(
    D: int | float | np.integer | np.floating,
    E: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Converts D and E zero-field splitting parameters into a 3x3
    spin interaction matrix."""

    # Check consistency
    _grumble(D, E, alp, bet, gam)

    # Compute the matrix in the eigenframe
    M = np.array([[-D / 3 + E, 0, 0], [0, -D / 3 - E, 0], [0, 0, 2 * D / 3]], dtype=float)

    # Rotate the molecule
    R = euler2dcm(alp, bet, gam)
    M = R @ M @ R.T

    # Tidy up the double precision
    M = M - np.eye(3) * np.trace(M) / 3
    M = (M + M.T) / 2

    return M


def _grumble(
    D: int | float | np.integer | np.floating,
    E: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Input validation for zfs2mat."""

    # All inputs must be real scalars
    for name, val in [('D', D), ('E', E), ('alp', alp), ('bet', bet), ('gam', gam)]:
        if not isinstance(val, (int, float, np.integer, np.floating)) or not isnumeric(val):
            raise ValueError('all inputs must be real scalars.')
        if np.iscomplex(val):
            raise ValueError('all inputs must be real scalars.')
        if not np.isscalar(val):
            raise ValueError('all inputs must be real scalars.')
