"""
Matrix products involving an Opium object. Syntax:

    c = mtimes(a, b)

Parameters:

    a, b - Opium objects or numerical arrays

Outputs:

    c    - multiplication result

Translated from @opium/mtimes.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=opium/mtimes.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium


def mtimes(
    a: Opium | np.ndarray | sps.spmatrix | float | complex,
    b: Opium | np.ndarray | sps.spmatrix | float | complex,
) -> Opium | np.ndarray | sps.spmatrix:
    """Matrix product involving at least one Opium object.

    Handles all combinations of Opium-scalar, Opium-matrix,
    matrix-Opium, scalar-Opium, and Opium-Opium products.

    Parameters
    ----------
    a : Opium or numeric
        First operand.

    b : Opium or numeric
        Second operand.

    Returns
    -------
    Opium or np.ndarray or sps.spmatrix
        The multiplication result.
    """

    a_is_opium = isinstance(a, Opium)
    b_is_opium = isinstance(b, Opium)

    # When A is a scalar (not opium)
    # DIV: 3f7900309563a82b8a9b76
    if not a_is_opium and _takes_scalar_branch(a, 1, b):
        # Return opium multiplied by A
        return Opium(b.dim, _scalar_value(a) * b.coeff)

    # When A is not a scalar (it is a matrix)
    if not a_is_opium and _is_numeric_array(a):
        # Check dimension
        if a.shape[1] != b.dim:
            raise ValueError('matrix dimensions are not consistent.')

        # Return A scaled by opium coefficient
        return b.coeff * a

    # When B is a scalar (not opium)
    if not b_is_opium and _takes_scalar_branch(b, 0, a):
        # Return opium multiplied by B
        return Opium(a.dim, a.coeff * _scalar_value(b))

    # When B is not a scalar (it is a matrix)
    if not b_is_opium and _is_numeric_array(b):
        # Check dimension
        if a.dim != b.shape[0]:
            raise ValueError('matrix dimensions are not consistent.')

        # Return B scaled by opium coefficient
        return a.coeff * b

    # When both are opia
    if a_is_opium and b_is_opium:
        # Check dimension
        if a.dim != b.dim:
            raise ValueError('matrix dimensions are not consistent.')

        # Update the coefficient
        return Opium(a.dim, a.coeff * b.coeff)

    # Complain and bomb out
    raise ValueError('operands must be either numeric or opium objects.')


def _is_numeric_array(x: object) -> bool:
    """Return True if x is an ndarray or sparse matrix."""
    return isinstance(x, (np.ndarray, sps.spmatrix))


def _is_one_element(x: object) -> bool:
    """Return True for a one-element numeric array or sparse matrix."""
    return _is_numeric_array(x) and np.prod(x.shape) == 1 and np.issubdtype(x.dtype, np.number)


def _takes_scalar_branch(x: object, axis: int, opium: Opium) -> bool:
    """Return True for a number, or a one-element numeric array that the matrix branch cannot take."""

    if np.isscalar(x):
        return True
    return _is_one_element(x) and (x.ndim <= axis or opium.dim != 1)


def _scalar_value(x: object) -> object:
    """Return the number that a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0]
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0]
    return x
