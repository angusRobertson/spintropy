"""
Converts linear serpentine indexing of matrices into their
k,q indexing. In base-1 indexing convention:

              (1,1)(1,2)(1,3)     (1)(3)(6)
              (2,1)(2,2)(2,3) <=> (2)(5)(8)
              (3,1)(3,2)(3,3)     (4)(7)(9)

and in base 0 indexing convention:

              (0,0)(0,1)(0,2)     (0)(2)(5)
              (1,0)(1,1)(1,2) <=> (1)(4)(7)
              (2,0)(2,1)(2,2)     (3)(6)(8)

Syntax:

    row_idx, col_idx = lin2kq(dim, lin_idx, idx_base)

Parameters:

    dim      - matrix dimension

    lin_idx  - linear serpentine indices, an
               array of integers

    idx_base - indexing base, 0 or 1

Outputs:

    row_idx  - row indices, an array of the
               same size as lin_idx

    col_idx  - col indices, an array of the
               same size as lin_idx

Translated from lin2kq.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lin2kq.m

"""

from __future__ import annotations

import numpy as np

from spintropy import serpentine


def lin2kq(
    dim: int | float | np.integer | np.floating | np.ndarray,
    lin_idx: int | float | np.integer | np.floating | np.ndarray | list,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts linear serpentine indices into row and column indices.

    The serpentine numbering runs along the anti-diagonals of a dim x dim
    matrix; this function inverts it by looking each linear index up in the
    serpentine matrix itself.

    Parameters
    ----------
    dim : int
        Dimension of the matrix being indexed, a positive integer. Called
        N in the error messages.

    lin_idx : int or numpy.ndarray
        Linear serpentine indices, an array of integers, each of them in
        the closed interval [idx_base, dim**2 - 1 + idx_base]. Called I in
        the error messages.

    idx_base : int
        Indexing base, 0 or 1, applying to both the input indices and the
        returned row and column indices.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        (row_idx, col_idx) -- row and column indices in the requested
        indexing base, each of them the same shape as lin_idx.
    """

    # Check consistency
    _grumble(dim, lin_idx, idx_base)

    # Take the two scalars as plain integers, so that a size-one array
    # never reaches the serpentine builder or the branch below
    dim = int(np.asarray(dim).item())
    idx_base = int(np.asarray(idx_base).item())

    # Take the index set as an array, so that its shape is available
    lin_idx = np.asarray(lin_idx)

    # Serpentine matrix
    s = serpentine(dim, idx_base)

    # Direct look-up
    if idx_base == 0:
        # 0-base indexing
        row_idx, col_idx = _serpentine_lookup(s, lin_idx)
        row_idx -= 1
        col_idx -= 1

    elif idx_base == 1:
        # 1-base indexing
        row_idx, col_idx = _serpentine_lookup(s, lin_idx)

    else:
        # Complain and bomb out
        raise ValueError('unsupported indexing base.')

    return row_idx, col_idx


def _serpentine_lookup(s: np.ndarray, lin_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position-wise look-up of serpentine indices in the serpentine matrix.

    Parameters
    ----------
    s : numpy.ndarray
        Serpentine matrix, in the same indexing base as lin_idx.

    lin_idx : numpy.ndarray
        Linear serpentine indices, an array of any shape.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        (row_idx, col_idx) -- one-based row and column indices, each of
        them the same shape as lin_idx.
    """

    # Preallocate the outputs, which keep the shape of the index set
    # DIV: 0961b0831972472f752f15
    row_idx = np.zeros(lin_idx.shape, dtype=int)
    col_idx = np.zeros(lin_idx.shape, dtype=int)

    # One look-up per element, written back at the position it came from
    # KEEP: af9cd3aa7ce987349b9653
    for position in np.ndindex(lin_idx.shape):
        rows, cols = np.nonzero(s == lin_idx[position])
        row_idx[position] = rows.item() + 1
        col_idx[position] = cols.item() + 1

    return row_idx, col_idx


def _grumble(
    dim: int | float | np.integer | np.floating | np.ndarray,
    lin_idx: int | float | np.integer | np.floating | np.ndarray | list,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for lin2kq inputs.

    Parameters
    ----------
    dim : int
        Must be a positive real integer.

    lin_idx : int or numpy.ndarray
        Must hold real integers within the range of the matrix.

    idx_base : int
        Must be 0 or 1.
    """

    # The indexing base must be a real numeric scalar equal to 0 or 1, a
    # size-one array included
    # DIV: 0c66b4a8064c00a13d47ef
    base_array = np.asarray(idx_base)
    if not _is_real_numeric(base_array) or base_array.size != 1 or base_array.ravel()[0] not in (0, 1):
        raise ValueError('idx_base must be 0 or 1.')
    base_value = float(base_array.ravel()[0])

    # The matrix dimension must be a real numeric scalar
    dim_array = np.asarray(dim)
    if not _is_real_numeric(dim_array) or dim_array.size != 1:
        raise ValueError('N must be a positive real integer.')

    # It must also be a whole number of at least one, which Inf and NaN fail
    dim_value = dim_array.ravel()[0]
    if not np.isfinite(dim_value) or dim_value != int(dim_value) or dim_value < 1:
        raise ValueError('N must be a positive real integer.')

    # The linear indices must be a real numeric array
    lin_array = np.asarray(lin_idx)
    if not _is_real_numeric(lin_array):
        raise ValueError('elements of I must be integers.')

    # Their elements must be whole numbers, which a non-finite element fails
    # as surely as a fractional one
    if not np.all(np.isfinite(lin_array)) or np.any(lin_array != np.floor(lin_array)):
        raise ValueError('elements of I must be integers.')

    # No index may precede the indexing base
    if np.any(lin_array < base_value):
        raise ValueError('I cannot be smaller than the indexing base.')

    # No index may run past the last element of the matrix
    if np.any(lin_array > (float(dim_value) ** 2 - 1.0 + base_value)):
        raise ValueError('element(s) of I overflow matrix dimension.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
