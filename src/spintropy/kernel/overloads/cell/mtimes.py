"""
Multiplies all entries of a cell array by a user-specified
matrix. Syntax:

    C = mtimes(A, B)

Parameters:

    A - a matrix or a list thereof

    B - a matrix or a list thereof

Outputs:

    C - the resulting list

Note: both arguments cannot be lists.

Translated from @cell/mtimes.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cell/mtimes.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def mtimes(a: list | np.ndarray | sps.spmatrix, b: list | np.ndarray | sps.spmatrix) -> list:
    """Matrix-multiply every element of a list by a matrix.

    Exactly one of the two arguments must be a list (cell array)
    and the other must be a numeric matrix.

    Parameters
    ----------
    a : list or numeric
        A list of matrices, or a single numeric matrix.

    b : list or numeric
        A list of matrices, or a single numeric matrix.

    Returns
    -------
    list
        The resulting list after matrix multiplication.
    """

    # Check consistency
    _grumble(a, b)

    # Decide the topology
    if isinstance(a, list) and _is_numeric(b):
        # Multiply every cell from the right
        c = [_mtimes_scalar_aware(a[n], b) for n in range(len(a))]

    elif _is_numeric(a) and isinstance(b, list):
        # Multiply every cell from the left
        c = [_mtimes_scalar_aware(a, b[n]) for n in range(len(b))]

    else:
        # Complain and bomb out
        raise ValueError('at least one argument must be numeric.')

    return c


def _is_numeric(x: object) -> bool:
    """Return True if x is a numeric type (scalar, ndarray, or sparse)."""
    return isinstance(x, (int, float, complex, np.number, np.ndarray, sps.spmatrix))


def _is_scalar(x: object) -> bool:
    """Return True for a number or a one-element dense array."""

    if isinstance(x, (int, float, complex, np.number)):
        return True
    if isinstance(x, np.ndarray):
        return x.size == 1
    return False


def _is_sparse_scalar(x: object) -> bool:
    """Return True for a one-element numeric sparse matrix."""
    return sps.issparse(x) and np.prod(x.shape) == 1 and np.issubdtype(x.dtype, np.number)


def _refuses_1x1_product(other: object, axis: int) -> bool:
    """Return True for a matrix that no 1x1 can matrix-multiply along axis; a nested list or a 0-d object is not one."""

    if isinstance(other, list):
        return False
    other_shape = np.shape(other)
    return len(other_shape) > 0 and other_shape[axis] != 1


def _sparse_scaled(scalar: sps.spmatrix, x: object) -> object:
    """Multiply x by a 1x1 sparse matrix; a two-dimensional result comes back sparse."""

    product = scalar.toarray().reshape(-1)[0] * x
    if isinstance(product, np.ndarray) and product.ndim == 2:
        return scalar.__class__(product)
    return product


def _mtimes_scalar_aware(a: object, b: object) -> object:
    """Product of two elements: a list dispatches back here, a 1x1 operand scales, otherwise a matrix product."""

    # A nested cell is a cell to this function again
    if isinstance(a, list) or isinstance(b, list):
        return mtimes(a, b)

    # DIV: 5546921cb56f9dd8c9f61c
    if _is_scalar(a):
        return np.asarray(a).reshape(-1)[0] * b
    if _is_scalar(b):
        return a * np.asarray(b).reshape(-1)[0]

    # A 1x1 sparse operand scales wherever no matrix product can take it
    # DIV: 24634ca523d3d513ffb5dc
    if _is_sparse_scalar(a) and _refuses_1x1_product(b, 0):
        return _sparse_scaled(a, b)
    if _is_sparse_scalar(b) and _refuses_1x1_product(a, -1):
        return _sparse_scaled(b, a)
    return a @ b


def _grumble(a: list | np.ndarray | sps.spmatrix, b: list | np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for mtimes inputs."""

    if not isinstance(a, list) and not _is_numeric(a):
        raise ValueError('A must be either numeric or a cell array.')
    if not isinstance(b, list) and not _is_numeric(b):
        raise ValueError('B must be either numeric or a cell array.')
