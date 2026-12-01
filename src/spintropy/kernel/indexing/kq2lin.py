"""
Converts k,q indexing of matrices into their linear
serpentine indexing. In base 1 indexing convention:

              (1,1)(1,2)(1,3)     (1)(3)(6)
              (2,1)(2,2)(2,3) <=> (2)(5)(8)
              (3,1)(3,2)(3,3)     (4)(7)(9)

and in base 0 indexing convention:

              (0,0)(0,1)(0,2)     (0)(2)(5)
              (1,0)(1,1)(1,2) <=> (1)(4)(7)
              (2,0)(2,1)(2,2)     (3)(6)(8)

Syntax:

    lin_idx = kq2lin(dim, k_idx, q_idx, idx_base)

Parameters:

    dim      - matrix dimension, a scalar

    k_idx    - first index, positive integer
               array of any size

    q_idx    - second index, positive integer
               array of the same size as k_idx

    idx_base - indexing base, 0 or 1

Outputs:

    lin_idx  - linear serpentine index, an ar-
               ray of the same size as inputs

Translated from kq2lin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kq2lin.m

"""

from __future__ import annotations

import numpy as np

from spintropy import serpentine


def kq2lin(
    dim: int | float | np.integer | np.floating | np.ndarray,
    k_idx: int | float | np.integer | np.floating | np.ndarray,
    q_idx: int | float | np.integer | np.floating | np.ndarray,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray | np.integer:
    """Converts (k, q) matrix subscripts into linear serpentine indices.

    Looks the subscripts up in the serpentine index table of a dim x dim
    matrix. Both the subscripts and the returned linear index are stated
    in the base named by idx_base, so nothing is rebased here.

    Parameters
    ----------
    dim : int
        Matrix dimension, a scalar. A size-one array is accepted.

    k_idx : int or numpy.ndarray
        First (row) indices, an integer array of any size.

    q_idx : int or numpy.ndarray
        Second (column) indices, an integer array of the same size
        as k_idx.

    idx_base : int
        Indexing base, 0 or 1.

    Returns
    -------
    numpy.ndarray or numpy.integer
        Linear serpentine indices, of the same shape as the inputs. A
        scalar input yields a numpy integer scalar.
    """

    # Check consistency
    _grumble(dim, k_idx, q_idx, idx_base)

    # Take the dimension and the indexing base as plain integers, so that a
    # size-one array never reaches the serpentine builder or the comparisons
    dim_val = int(np.asarray(dim).ravel()[0])
    base_val = int(np.asarray(idx_base).ravel()[0])

    # Serpentine matrix, held in an integer dtype
    # DIV: 5cbcac3c3284e88f2ef01a
    serp = np.asarray(serpentine(dim_val, base_val), dtype=int)

    # Subscript arrays, likewise integer, whose whole-number values the
    # grumble has already checked
    k_arr = np.asarray(k_idx, dtype=int)
    q_arr = np.asarray(q_idx, dtype=int)

    # Direct look-up, vectorised over the whole subscript array
    # DIV: 16851f02d3cb0b38ab1dce
    if base_val == 0:
        # 0-base indexing
        lin_idx = serp[k_arr, q_arr]

    elif base_val == 1:
        # 1-base indexing
        lin_idx = serp[k_arr - 1, q_arr - 1]

    else:
        # Complain and bomb out
        # KEEP: 96c1304ad9822ffd23303b
        raise ValueError('unsupported indexing base.')

    return lin_idx


def _grumble(
    dim: int | float | np.integer | np.floating | np.ndarray,
    k_idx: int | float | np.integer | np.floating | np.ndarray,
    q_idx: int | float | np.integer | np.floating | np.ndarray,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Input validation for kq2lin.

    Parameters
    ----------
    dim : int
        Matrix dimension, must be a real integer scalar.

    k_idx : int or numpy.ndarray
        First (row) indices, must be real integers.

    q_idx : int or numpy.ndarray
        Second (column) indices, must be real integers.

    idx_base : int
        Indexing base, must be 0 or 1.
    """

    # The indexing base must be a real numeric scalar equal to 0 or 1, a
    # size-one array included
    base_arr = np.asarray(idx_base)
    if not _is_real_numeric(base_arr) or base_arr.size != 1 or base_arr.ravel()[0] not in (0, 1):
        raise ValueError('idx_base must be 0 or 1.')

    # The matrix dimension must be a scalar, checked before it is checked
    # for being numeric, so that a non-scalar gets this message
    dim_arr = np.asarray(dim)
    if dim_arr.size != 1:
        raise ValueError('N must be a scalar.')

    # All three of the dimension and the two subscript arrays must be real
    # numeric arrays of whole numbers
    k_arr = np.asarray(k_idx)
    q_arr = np.asarray(q_idx)
    if (
        not _is_real_numeric(dim_arr)
        or not _is_whole(dim_arr)
        or not _is_real_numeric(k_arr)
        or not _is_whole(k_arr)
        or not _is_real_numeric(q_arr)
        or not _is_whole(q_arr)
    ):
        raise ValueError('all elements of the inputs must be real integers.')

    # Pull the two scalars out for the range comparisons below
    dim_val = dim_arr.ravel()[0]
    base_val = base_arr.ravel()[0]

    # The matrix dimension cannot be smaller than the indexing base
    if dim_val < base_val:
        raise ValueError('N cannot be smaller than the indexing base.')

    # Neither subscript array can reach below the indexing base
    if np.any(k_arr < base_val) or np.any(q_arr < base_val):
        raise ValueError('K and Q cannot be smaller than the indexing base.')

    # The two subscript arrays must have the same size
    # DIV: 444ed7da4afc04f13cd1ee
    if k_arr.shape != q_arr.shape:
        raise ValueError('K and Q arrays must have the same size.')

    # Neither subscript array can overflow the matrix dimension
    if np.any(k_arr > dim_val - 1 + base_val) or np.any(q_arr > dim_val - 1 + base_val):
        raise ValueError('element(s) of K or Q overflow matrix dimension.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


def _is_whole(array: np.ndarray) -> bool:
    """True when every element of a numeric array is a finite whole number.

    The test is on the values, and a non-finite element fails it. An empty
    array passes.
    """

    return bool(np.all(np.isfinite(array))) and bool(np.all(np.mod(array, 1) == 0))
