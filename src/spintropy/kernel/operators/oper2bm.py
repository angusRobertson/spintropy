"""
Bosonic monomial operator expansion of a user-specified
square matrix. Syntax:

    (states, coeffs) = oper2bm(a)

Parameters:

    a      - a square matrix, dense or sparse

Outputs:

    states - states, in the Spinach BM basis indexing
             convention, that contribute to the operator
             in question; use lin2kq() to convert to K,Q
             bosonic monomial indices

    coeffs - coefficients with which the BMs enter
             the linear combination

Translated from oper2bm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=oper2bm.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import boson_mono, hdot


def oper2bm(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> tuple[np.ndarray, np.ndarray]:
    """Expands a square matrix over bosonic monomial operators.

    The monomials are not orthogonal, so the expansion coefficients
    come from a linear solve against their Gram matrix rather than
    from a projection.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        A square matrix of any dimension. A bare number is accepted
        as a 1x1 matrix.

    Returns
    -------
    states : ndarray
        Zero-based Spinach BM linear indices contributing to the
        operator. Use lin2kq to convert to (K, Q) indices.

    coeffs : ndarray
        Complex coefficients with which the BMs enter the linear
        combination, aligned with states.
    """

    # Check consistency
    _grumble(a)

    # A bare number is taken as a 1x1 matrix
    if not sps.issparse(a):
        a = np.atleast_2d(a)

    # Bosonic monomials
    bm = boson_mono(a.shape[0])
    nlevels = a.shape[0]

    # Compute the overlap matrix
    overlap = np.zeros((nlevels**2, nlevels**2), dtype=complex)
    for n in range(nlevels**2):
        for k in range(nlevels**2):
            overlap[n, k] = hdot(bm[n], bm[k])

    # Get the expansion coefficients
    coeffs = np.zeros(nlevels**2, dtype=complex)
    for n in range(nlevels**2):
        coeffs[n] = hdot(bm[n], a)
    # DIV: 93e8ea1ac6f00b0e4cdb09
    coeffs = sla.solve(overlap, coeffs)

    # List the states
    # KEEP: faee86557110928ef8a86d
    states = np.arange(len(bm))

    # Drop negligible states
    idx = np.abs(coeffs) > 10 * np.finfo(float).eps
    coeffs = coeffs[idx]
    states = states[idx]

    return states, coeffs


def _grumble(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> None:
    """Consistency enforcement for oper2bm inputs.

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
    # DIV: 6bf7ea55d9769b2c8f81fa
    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError('a must be a square matrix.')

    # It must be two-dimensional and square
    if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('a must be a square matrix.')
