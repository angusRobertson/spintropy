"""
Molecular connectivity matrix calculator.

Uses an N*log(N) asymptotic complexity scaling with respect to
the number of atoms. Syntax:

    conmatrix = conmat(xyz, r0)

Parameters:

    xyz  - an array with N rows and three columns, giving the
           Cartesian coordinates of each particle

    r0   - the distance below which the particles are to be
           considered "connected"

Output:

    conmatrix - a sparse logical matrix (csc_matrix with bool
                dtype) containing True at positions corresponding
                to connected particles

Translated from conmat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=conmat.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def conmat(xyz: np.ndarray, r0: int | float | np.integer | np.floating) -> sps.csc_matrix:
    """Compute molecular connectivity matrix from coordinates.

    Parameters
    ----------
    xyz : numpy.ndarray
        Real array of shape (N, 3) with Cartesian coordinates.
    r0 : float
        Distance threshold below which particles are connected.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse boolean connectivity matrix of shape (N, N).
    """

    # Check consistency
    _grumble(xyz, r0)

    # Get the number of particles
    n_particles = xyz.shape[0]

    # Sort X coordinates
    x_index = np.argsort(xyz[:, 0])
    x_sorted = xyz[x_index, 0]

    # Scan X coordinates
    A = np.zeros((n_particles, n_particles), dtype=bool)
    for n in range(n_particles):
        for k in range(n + 1, n_particles):
            if abs(x_sorted[n] - x_sorted[k]) < r0:
                A[x_index[n], x_index[k]] = True
                A[x_index[k], x_index[n]] = True
            else:
                break

    # Sort Y coordinates
    y_index = np.argsort(xyz[:, 1])
    y_sorted = xyz[y_index, 1]

    # Scan Y coordinates
    B = np.zeros((n_particles, n_particles), dtype=bool)
    for n in range(n_particles):
        for k in range(n + 1, n_particles):
            if abs(y_sorted[n] - y_sorted[k]) < r0:
                B[y_index[n], y_index[k]] = True
                B[y_index[k], y_index[n]] = True
            else:
                break

    # Sort Z coordinates
    z_index = np.argsort(xyz[:, 2])
    z_sorted = xyz[z_index, 2]

    # Scan Z coordinates
    C = np.zeros((n_particles, n_particles), dtype=bool)
    for n in range(n_particles):
        for k in range(n + 1, n_particles):
            if abs(z_sorted[n] - z_sorted[k]) < r0:
                C[z_index[n], z_index[k]] = True
                C[z_index[k], z_index[n]] = True
            else:
                break

    # Compile the dirty matrix
    conmatrix = A & B & C

    # Clean up the matrix by checking actual distances
    rows, cols = np.nonzero(conmatrix)
    for n in range(len(rows)):
        if np.linalg.norm(xyz[rows[n], :] - xyz[cols[n], :], 2) > r0:
            conmatrix[rows[n], cols[n]] = False

    # Convert to sparse
    conmatrix = sps.csc_matrix(conmatrix)

    return conmatrix


def _grumble(xyz: np.ndarray, r0: int | float | np.integer | np.floating) -> None:
    """Input validation for conmat.

    Parameters
    ----------
    xyz : numpy.ndarray
        Must be a real matrix with three columns.
    r0 : float
        Must be a positive real number.
    """

    # Check xyz
    if not isinstance(xyz, np.ndarray):
        raise ValueError('xyz parameter should be a real matrix with three columns.')
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('xyz parameter should be a real matrix with three columns.')
    if not np.isrealobj(xyz):
        raise ValueError('xyz parameter should be a real matrix with three columns.')

    # Check r0
    if not isinstance(r0, (int, float, np.integer, np.floating)):
        raise ValueError('r0 must be a positive real number.')
    if not np.isreal(r0) or r0 <= 0:
        raise ValueError('r0 must be a positive real number.')
