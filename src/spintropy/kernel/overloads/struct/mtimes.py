"""
Multiplies all entries of a structure by a user-specified
matrix. Nested structures are processed recursively. Syntax:

    str_out = mtimes(M, str_in)

Parameters:

    M      - any numeric object (scalar, matrix, etc.)

    str_in - a dictionary with numeric values

Outputs:

    str_out - the resulting dictionary

Translated from @struct/mtimes.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=struct/mtimes.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.mtimes import mtimes as cell_mtimes


def mtimes(m: np.ndarray | sps.spmatrix | float | complex | int, str_in: dict) -> dict:
    """Multiply all values of a dictionary by a numeric object.

    Nested dictionaries are processed recursively: if a value
    is itself a dictionary, ``mtimes`` is called on it.

    Parameters
    ----------
    m : numeric
        A scalar, matrix, or other numeric object.

    str_in : dict
        A dictionary with numeric or dict sub-values.

    Returns
    -------
    dict
        The resulting dictionary with multiplied values.
    """

    # Check consistency
    _grumble(m, str_in)

    # Loop over field names
    str_out = {}
    for key in str_in:
        # Recursive call for each field name
        val = str_in[key]
        if isinstance(val, dict):
            str_out[key] = mtimes(m, val)
        elif isinstance(val, list):
            # DIV: 8cec856afe4d48b5d82a6b
            str_out[key] = cell_mtimes(m, val)
        else:
            str_out[key] = _mtimes_scalar_aware(m, val)

    return str_out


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
    """Multiply x by a 1x1 sparse matrix, keeping a matrix product sparse."""

    product = scalar.toarray().reshape(-1)[0] * x
    if isinstance(product, np.ndarray) and product.ndim == 2:
        return scalar.__class__(product)
    return product


def _mtimes_scalar_aware(a: object, b: object) -> object:
    """Multiply two operands: a one-element operand scales the other, otherwise a matrix product."""

    # DIV: 8e1c5b0d4a276f39c0b1ea
    if _is_scalar(a):
        return np.asarray(a).reshape(-1)[0] * b
    if _is_scalar(b):
        return a * np.asarray(b).reshape(-1)[0]

    # A 1x1 sparse operand scales wherever no matrix product can take it
    # DIV: 84e50132f86e000d336671
    if _is_sparse_scalar(a) and _refuses_1x1_product(b, 0):
        return _sparse_scaled(a, b)
    if _is_sparse_scalar(b) and _refuses_1x1_product(a, -1):
        return _sparse_scaled(b, a)
    return a @ b


def _grumble(m: np.ndarray | sps.spmatrix | float | complex | int, str_in: dict) -> None:
    """Consistency enforcement for struct mtimes inputs."""

    if not isinstance(m, (int, float, complex, np.number, np.ndarray, sps.spmatrix)):
        raise ValueError('the first argument must be numeric.')
    if not isinstance(str_in, dict):
        raise ValueError('the second argument must be a structure.')
