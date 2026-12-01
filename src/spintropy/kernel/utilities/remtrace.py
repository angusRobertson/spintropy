"""
Subtracts an appropriate multiple of the unit matrix to make
the input matrix traceless. Syntax:

    A = remtrace(A)

Parameters:

    A - a square matrix

Outputs:

    A - a square matrix with a zero trace

Translated from remtrace.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=remtrace.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def remtrace(a: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Remove the trace from a square matrix.

    Subtracts ``trace(A) / n * eye(n)`` from ``A``, producing a
    traceless matrix. Handles both dense and sparse matrices,
    preserving sparsity when the input is sparse.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        A square matrix.

    Returns
    -------
    ndarray or scipy sparse matrix
        The input matrix with its trace removed.
    """

    # Check consistency
    _grumble(a)

    # Get the dimension
    dim = a.shape[0]

    # Kill the trace
    if sps.issparse(a):
        # Sparse path: use diagonal sum for trace, sparse identity
        tr = a.diagonal().sum()
        result = a - sps.eye(dim, format=a.format) * (tr / dim)
    else:
        # Dense path: use numpy trace and identity
        tr = np.trace(a)
        result = a - np.eye(dim) * (tr / dim)

    return result


def _grumble(a: np.ndarray | sps.spmatrix) -> None:
    """Input validation for remtrace.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        Must be a square numeric matrix.
    """

    # Check that the input is numeric
    if not (isinstance(a, np.ndarray) or sps.issparse(a)):
        raise ValueError('A must be a square matrix.')

    # Check that the matrix is square
    if a.shape[0] != a.shape[1]:
        raise ValueError('A must be a square matrix.')
