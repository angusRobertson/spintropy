"""
Multiplies all entries of a cell array by a user-specified
scalar or a matching-dimension numeric array. Syntax:

    C = times(A, B)

Parameters:

    A - a numeric array or a list thereof

    B - a numeric array or a list thereof

Outputs:

    C - the resulting list

Note: both arguments cannot be lists.

Translated from @cell/times.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/times.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.mtimes import mtimes as cell_mtimes


def times(a: list | np.ndarray, b: list | np.ndarray) -> list:
    """Element-wise scalar multiplication of list elements.

    Exactly one argument must be a list and the other must be a
    numeric scalar or a numeric array of matching length. Each
    element of the list is multiplied by the scalar, or by the
    corresponding element of the numeric array.

    Parameters
    ----------
    a : list or array-like
        A list of matrices, or a numeric array of scalars.

    b : list or array-like
        A list of matrices, or a numeric array of scalars.

    Returns
    -------
    list
        The resulting list after element-wise scalar multiplication.
    """

    # Check consistency
    _grumble(a, b)

    # Decide the topology
    # DIV: 1f9385c039a70720ae7b55
    if isinstance(a, list) and _is_scalar(b):
        # Multiply every cell by the scalar
        c = [
            cell_mtimes(a[n], b) if isinstance(a[n], list) else _restore_sparse(a[n] * _scalar_value(b), b)
            for n in range(len(a))
        ]

    elif _is_scalar(a) and isinstance(b, list):
        # Multiply every cell by the scalar
        c = [
            cell_mtimes(a, b[n]) if isinstance(b[n], list) else _restore_sparse(_scalar_value(a) * b[n], a)
            for n in range(len(b))
        ]

    elif isinstance(a, list) and _is_numeric_array(b):
        # Ensure b is indexable
        b_arr = np.asarray(b).ravel()

        # Multiply every cell by corresponding scalar
        c = [cell_mtimes(a[n], b_arr[n]) if isinstance(a[n], list) else a[n] * b_arr[n] for n in range(len(a))]

    elif _is_numeric_array(a) and isinstance(b, list):
        # Ensure a is indexable
        a_arr = np.asarray(a).ravel()

        # Multiply every cell by corresponding scalar
        c = [cell_mtimes(a_arr[n], b[n]) if isinstance(b[n], list) else a_arr[n] * b[n] for n in range(len(b))]

    else:
        # Complain and bomb out
        raise ValueError('at least one argument must be numeric.')

    return c


def _is_numeric(x: object) -> bool:
    """Return True if x is a numeric type (scalar, ndarray, or sparse)."""
    return isinstance(x, (int, float, complex, np.number, np.ndarray, sps.spmatrix))


def _is_numeric_array(x: object) -> bool:
    """Return True if x is a numeric array or scalar (not a list)."""
    return isinstance(x, (int, float, complex, np.number, np.ndarray))


def _is_scalar(x: object) -> bool:
    """Return True for a number or a one-element numeric array; a bool is not a number."""

    if isinstance(x, (bool, np.bool_)):
        return False
    if isinstance(x, (int, float, complex, np.number)):
        return True
    if isinstance(x, np.ndarray) or sps.issparse(x):
        return np.prod(x.shape) == 1 and np.issubdtype(x.dtype, np.number)
    return False


def _scalar_value(x: object) -> object:
    """Return the number that a number or a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0]
    return np.asarray(x).reshape(-1)[0]


def _restore_sparse(product: object, scalar: object) -> object:
    """Return the product as a sparse matrix of the multiplier's format when the multiplier is a 1x1 sparse."""

    if not sps.issparse(scalar):
        return product
    if np.isscalar(product) or (isinstance(product, np.ndarray) and product.ndim == 2):
        return sps.csr_matrix(np.atleast_2d(product)).asformat(scalar.format)
    return product


def _grumble(a: list | np.ndarray, b: list | np.ndarray) -> None:
    """Consistency enforcement for times inputs."""

    if not isinstance(a, list) and not _is_numeric(a):
        raise ValueError('A must be either numeric or a cell array.')
    if not isinstance(b, list) and not _is_numeric(b):
        raise ValueError('B must be either numeric or a cell array.')
    if isinstance(a, list) and isinstance(b, list):
        raise ValueError('both arguments cannot be cell arrays.')

    # A scalar matches a cell array of any size
    if _is_scalar(a) or _is_scalar(b):
        return

    # Check matching dimensions
    len_a = len(a) if isinstance(a, list) else np.asarray(a).size
    len_b = len(b) if isinstance(b, list) else np.asarray(b).size
    if len_a != len_b:
        raise ValueError('the array of scalars and the cell array must have the same dimensions.')
