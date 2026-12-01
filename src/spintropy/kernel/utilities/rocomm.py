"""
Right-ordered nested commutator [[[[A[0], A[1]], A[2]], A[3]], ...]
built from the user-supplied matrices. Syntax:

    C = rocomm(A)

Parameters:

    A   - a list of square matrices

Outputs:

    C   - right-ordered nested commutator

Translated from rocomm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rocomm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def rocomm(A: list) -> np.ndarray | sps.spmatrix:
    """Computes the right-ordered nested commutator of a list of matrices.

    Parameters
    ----------
    A : list
        A list of square matrices (dense or sparse).

    Returns
    -------
    numpy.ndarray or scipy.sparse matrix
        The right-ordered nested commutator
        [[[[A[0], A[1]], A[2]], A[3]], ...]
    """

    # Check consistency
    _grumble(A)

    # Nest the commutators
    C = A[0]
    for n in range(1, len(A)):
        C = C @ A[n] - A[n] @ C

    return C


def _grumble(A: list) -> None:
    """Consistency enforcement for rocomm inputs."""

    if not isinstance(A, list):
        raise ValueError('A must be a list of square matrices.')
    for mat in A:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('A must be a list of square matrices.')
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError('A must be a list of square matrices.')
