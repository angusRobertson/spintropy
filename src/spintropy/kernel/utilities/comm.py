"""
A simple shorthand for the commutator of two
matrices. Syntax:

    C = comm(A, B)

Parameters:

    A, B - square matrices

Outputs:

    C    - a square matrix

Translated from comm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=comm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def comm(a: np.ndarray | sps.spmatrix, b: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Commutator of two square matrices: C = A @ B - B @ A.

    Parameters
    ----------
    a : np.ndarray or sps.spmatrix
        A square matrix (dense or sparse).

    b : np.ndarray or sps.spmatrix
        A square matrix (dense or sparse).

    Returns
    -------
    c : np.ndarray or sps.spmatrix
        The commutator [A, B] = A @ B - B @ A.
    """

    # Check consistency
    _grumble(a, b)

    # Compute the commutator
    c = a @ b - b @ a

    return c


def _grumble(a: np.ndarray | sps.spmatrix, b: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for comm function inputs."""

    # Both inputs must be numeric arrays
    if not isinstance(a, (np.ndarray, sps.spmatrix)):
        raise ValueError('both inputs must be numeric.')
    if not isinstance(b, (np.ndarray, sps.spmatrix)):
        raise ValueError('both inputs must be numeric.')

    # Both inputs must be square matrices
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('both inputs must be square matrices.')
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError('both inputs must be square matrices.')
