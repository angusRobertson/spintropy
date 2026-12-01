"""
Spherical grid direct product. Tiles one grid using the rotations of
the other. Grids should be supplied using Euler angles in three col-
umns [alphas betas gammas] in radians. Syntax:

   angles, weights = grid_kron(angles1, weights1, angles2, weights2)

Parameters:

   angles1 - Euler angles (ZYZ active) of the first grid,
             as (n1, 3) array [alpha beta gamma], radians

  weights1 - weights of the first grid, (n1,) array

   angles2 - Euler angles (ZYZ active) of the second grid,
             as (n2, 3) array [alpha beta gamma], radians

  weights2 - weights of the second grid, (n2,) array

Outputs:

    angles - Euler angles (ZYZ active) of the product grid,
             as (n1*n2, 3) array [alpha beta gamma], rad

   weights - weights of the product grid, (n1*n2,) array

Translated from grid_kron.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_kron.m

"""

from __future__ import annotations

import numpy as np

from spintropy import euler2qter, qter2euler


def grid_kron(
    angles1: np.ndarray,
    weights1: np.ndarray,
    angles2: np.ndarray,
    weights2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Spherical grid direct product.

    Parameters
    ----------
    angles1 : numpy.ndarray
        (n1, 3) array of Euler angles [alpha, beta, gamma] in
        radians (ZYZ active convention) for the first grid.

    weights1 : numpy.ndarray
        (n1,) array of weights for the first grid.

    angles2 : numpy.ndarray
        (n2, 3) array of Euler angles [alpha, beta, gamma] in
        radians (ZYZ active convention) for the second grid.

    weights2 : numpy.ndarray
        (n2,) array of weights for the second grid.

    Returns
    -------
    angles : numpy.ndarray
        (n1*n2, 3) array of Euler angles for the product grid.

    weights : numpy.ndarray
        (n1*n2,) array of weights for the product grid.
    """

    # Check consistency
    _grumble(angles1, weights1, angles2, weights2)

    # Convert both grids to quaternions
    qter1 = euler2qter(angles1[:, 0], angles1[:, 1], angles1[:, 2])
    qter2 = euler2qter(angles2[:, 0], angles2[:, 1], angles2[:, 2])

    # Build a table of quaternion pairs
    n1 = angles1.shape[0]
    n2 = angles2.shape[0]
    u1 = np.kron(qter1['u'], np.ones(n2))
    u2 = np.kron(np.ones(n1), qter2['u'])
    i1 = np.kron(qter1['i'], np.ones(n2))
    i2 = np.kron(np.ones(n1), qter2['i'])
    j1 = np.kron(qter1['j'], np.ones(n2))
    j2 = np.kron(np.ones(n1), qter2['j'])
    k1 = np.kron(qter1['k'], np.ones(n2))
    k2 = np.kron(np.ones(n1), qter2['k'])

    # Multiply up quaternions
    qter = {
        'u': u1 * u2 - i1 * i2 - j1 * j2 - k1 * k2,
        'i': u1 * i2 + i1 * u2 + j1 * k2 - k1 * j2,
        'j': u1 * j2 - i1 * k2 + j1 * u2 + k1 * i2,
        'k': u1 * k2 + i1 * j2 - j1 * i2 + k1 * u2,
    }

    # Convert quaternions into angles
    alphas, betas, gammas = qter2euler(qter)
    angles = np.column_stack([alphas, betas, gammas])

    # Tile the weights
    weights = np.kron(weights1, weights2)

    return angles, weights


def _grumble(angles1: np.ndarray, weights1: np.ndarray, angles2: np.ndarray, weights2: np.ndarray) -> None:
    """Consistency enforcement for grid_kron."""
    if (
        not isinstance(angles1, np.ndarray)
        or not np.isreal(angles1).all()
        or angles1.ndim != 2
        or angles1.shape[1] != 3
    ):
        raise ValueError('angles1 must be a real matrix with three columns.')
    if (
        not isinstance(angles2, np.ndarray)
        or not np.isreal(angles2).all()
        or angles2.ndim != 2
        or angles2.shape[1] != 3
    ):
        raise ValueError('angles2 must be a real matrix with three columns.')
    weights1 = np.asarray(weights1)
    weights2 = np.asarray(weights2)
    if not np.isreal(weights1).all() or not np.all(np.isfinite(weights1)) or weights1.ndim != 1:
        raise ValueError('weights1 must be a 1D array of real numbers.')
    if not np.isreal(weights2).all() or not np.all(np.isfinite(weights2)) or weights2.ndim != 1:
        raise ValueError('weights2 must be a 1D array of real numbers.')
    if angles1.shape[0] != weights1.shape[0]:
        raise ValueError('the number of rows in angles1 and weights1 must be the same.')
    if angles2.shape[0] != weights2.shape[0]:
        raise ValueError('the number of rows in angles2 and weights2 must be the same.')
