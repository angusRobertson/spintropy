"""
Distributes an array in the user-specified dimension for parallel
processing. Here it is a no-op passthrough. Syntax:

    A = distrib_dim(A, dim)

Parameters:

    A    - a numerical array

    dim  - the distribution dimension

Output:

    A    - the same numerical array, unchanged

Note: this function validates inputs but returns the array unchanged.
      Parallel processing in Python should use multiprocessing, joblib,
      or dask as appropriate.

Mathworks, Inc.

Translated from distrib_dim.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=distrib_dim.m

"""

from __future__ import annotations

import numpy as np


def distrib_dim(A: np.ndarray, dim: int) -> np.ndarray:
    """Distributes an array along a specified dimension (a no-op here).

    This is a passthrough that validates inputs and returns the array
    unchanged.

    Parameters
    ----------
    A : ndarray
        A numerical array.
    dim : int
        The distribution dimension (0-based).

    Returns
    -------
    A : ndarray
        The same numerical array, unchanged.
    """

    # Check consistency
    _grumble(A, dim)

    # Return the array unchanged
    # DIV: 8dad9dcaafd1238043b7d7

    return A


def _grumble(A: np.ndarray, dim: int) -> None:
    """Consistency enforcement for distrib_dim inputs."""
    if not isinstance(A, np.ndarray):
        raise ValueError('A must be numeric.')
    if (
        not isinstance(dim, (int, float, np.integer, np.floating))
        or not np.isreal(dim)
        or not np.isscalar(dim)
        or dim != int(dim)
        or dim < 0
    ):
        raise ValueError('dim must be a non-negative integer.')
    if int(dim) >= A.ndim:
        raise ValueError('dim exceeds the number of dimensions in A.')
