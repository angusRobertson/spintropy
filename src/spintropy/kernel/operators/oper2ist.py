"""
Irreducible spherical tensor operator expansion of a user-
specified square matrix. Syntax:

    (states, coeffs) = oper2ist(a)

Parameters:

    a      - a square matrix, dense or sparse

Outputs:

    states - states, in the Spinach IST basis indexing
             convention, that contribute to the operator
             in question; use lin2lm() to convert to L,M
             spherical tensor indices

    coeffs - coefficients with which the ISTs enter
             the linear combination

Translated from oper2ist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=oper2ist.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hdot, irr_sph_ten


def oper2ist(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> tuple[np.ndarray, np.ndarray]:
    """Expands a square matrix over irreducible spherical tensors.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        A square matrix of any dimension. A bare number is accepted
        as a 1x1 matrix.

    Returns
    -------
    states : ndarray
        Zero-based Spinach IST linear indices contributing to the
        operator. Use lin2lm to convert to (L, M) indices.

    coeffs : ndarray
        Complex coefficients with which the ISTs enter the linear
        combination, aligned with states.
    """

    # Check consistency
    _grumble(a)

    # A bare number is taken as a 1x1 matrix
    if not sps.issparse(a):
        a = np.atleast_2d(a)

    # Spherical tensors
    t = irr_sph_ten(a.shape[0])

    # Get expansion coefficients and states
    coeffs = np.array([hdot(x, a) / hdot(x, x) for x in t], dtype=complex)
    # KEEP: 59c9438ca5108d1b03f85d
    states = np.arange(len(t))

    # Drop negligible states
    idx = np.abs(coeffs) > 10 * np.finfo(float).eps
    coeffs = coeffs[idx]
    states = states[idx]

    return states, coeffs


def _grumble(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> None:
    """Consistency enforcement for oper2ist inputs.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        Must be a square two-dimensional numeric matrix.
    """

    # A bare number or a 0-D array is taken as a 1x1 matrix
    if isinstance(a, (int, float, complex, np.number, np.ndarray)):
        matrix = np.atleast_2d(a)
    elif sps.issparse(a):
        matrix = a
    else:
        raise ValueError('a must be a square matrix.')

    # The dtype must be numeric, which a boolean array, an object array and
    # anything else that is not a number fail
    # DIV: a92d1ae74e7d3405d020aa
    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError('a must be a square matrix.')

    # It must be two-dimensional and square
    if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('a must be a square matrix.')
