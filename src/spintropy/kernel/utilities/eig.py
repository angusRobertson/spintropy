"""
Eigenvalues and eigenvectors of a square matrix, real when a real
matrix has only real eigenvalues, as MATLAB's eig returns them.

Syntax:

    values, vectors = eig(matrix)

Parameters:

    matrix  - a square two-dimensional numeric array

Outputs:

    values  - the eigenvalues, a one-dimensional array

    vectors - the eigenvectors, in the columns of a
              two-dimensional array

Note: there is no eig.m in Spinach. This is a MATLAB builtin, and this
      function exists because the answer of numpy.linalg.eig depends on
      numpy's version: until numpy 2.5 it returned real arrays for a real
      matrix with only real eigenvalues, and from 2.5 it always returns
      complex ones. The functions of this package expect the real ones.

Note: the outputs come in numpy's order and not in MATLAB's, and the
      eigenvalues are a vector and not a diagonal matrix.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://uk.mathworks.com/help/matlab/ref/eig.html

"""

from __future__ import annotations

import numpy as np


def eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors of a square matrix, real for a real matrix with only real eigenvalues."""

    # Check consistency
    _grumble(matrix)

    # The general solver, which from numpy 2.5 always answers in complex numbers
    values, vectors = np.linalg.eig(matrix)

    # A real matrix with only real eigenvalues has real eigenvectors too
    if not np.iscomplexobj(matrix) and np.all(values.imag == 0):
        return values.real, vectors.real
    return values, vectors


def _grumble(matrix: np.ndarray) -> None:
    """Consistency enforcement for eig function inputs."""

    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('matrix must be a square two-dimensional array.')

    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError('matrix must be numeric.')
