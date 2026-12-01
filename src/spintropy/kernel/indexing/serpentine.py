"""
Serpentine index matrix used in Spinach for single-index
numbering of matrix elements. Syntax:

    S = serpentine(nlevels, idx_base)

Parameters:

    nlevels  - dimension of the matrix, a
               positive real integer

    idx_base - indexing base, 0 or 1

Outputs:

    S        - serpentine matrix, for example (base 1):

                   (1 )(3 )(6 )(10)
                   (2 )(5 )(9 )(13)
                   (4 )(8 )(12)(15)
                   (7 )(11)(14)(16)

               or (with indexing set to base 0):

                   (0 )(2 )(5 )(9 )
                   (1 )(4 )(8 )(12)
                   (3 )(7 )(11)(14)
                   (6 )(10)(13)(15)

               the returned array is addressed from 0,
               as every numpy array is. The stored VALUES
               are not shifted by that -- their base is
               the one named by idx_base and nothing else

Translated from serpentine.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=serpentine.m

"""

from __future__ import annotations

import numpy as np


def serpentine(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Serpentine index matrix for single-index numbering of matrix elements.

    The numbering walks the anti-diagonals of an nlevels x nlevels matrix in
    order of increasing row-plus-column, and within each anti-diagonal from
    the lowest row to the highest one.

    Parameters
    ----------
    nlevels : int
        Dimension of the matrix, a positive real integer. A size-one array
        is accepted.

    idx_base : int
        Indexing base of the numbers stored in the returned matrix, 0 or 1.

    Returns
    -------
    numpy.ndarray
        The nlevels x nlevels serpentine matrix, held in an integer dtype.
        Its subscripts are 0-based, as every NumPy array's are; its stored
        values are in the base named by idx_base.
    """

    # Check consistency
    _grumble(nlevels, idx_base)

    # Take both arguments as plain integers, so that a size-one array never
    # reaches the grid builder or the base comparison below
    nlevels = int(np.asarray(nlevels).item())
    idx_base = int(np.asarray(idx_base).item())

    # Build the serpentine matrix, starting from 1-based row and column
    # subscript grids
    rows, cols = np.meshgrid(np.arange(1, nlevels + 1), np.arange(1, nlevels + 1), indexing='ij')

    # Flatten both grids in column-major order, down a column before moving right
    # KEEP: 7c7963c2138e1ea438146c
    rows = rows.ravel(order='F')
    cols = cols.ravel(order='F')

    # Order the flat positions by anti-diagonal, ties broken by descending row
    # DIV: b42b3404724dbc201f9d65
    idx = np.lexsort((-rows, rows + cols))

    # Number the positions in that order, laying the result back out
    # column-major so that the flat positions mean what they meant above
    # DIV: 4f6c5e1816946af8762c12
    serp_flat = np.zeros(nlevels**2, dtype=int)
    serp_flat[idx] = np.arange(1, nlevels**2 + 1)
    serp = serp_flat.reshape((nlevels, nlevels), order='F')

    # Adjust the indexing base
    if idx_base == 0:
        serp = serp - 1

    return serp


def _grumble(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
    idx_base: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for serpentine inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive integer.

    idx_base : int
        Must be 0 or 1.
    """

    # nlevels must be a real numeric scalar, a size-one array included
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive integer.')
    nlevels_array = np.asarray(nlevels)
    if not _is_real_numeric(nlevels_array) or nlevels_array.size != 1:
        raise ValueError('nlevels must be a positive integer.')

    # nlevels must be a whole number, and there must be at least one level;
    # Inf and NaN fail the whole-number test
    nlevels_value = nlevels_array.ravel()[0]
    if not np.isfinite(nlevels_value) or nlevels_value != int(nlevels_value) or nlevels_value < 1:
        raise ValueError('nlevels must be a positive integer.')

    # The indexing base must be a real numeric scalar equal to 0 or 1, and
    # the test is on the value, so a NaN or a fraction fails it
    idx_base_array = np.asarray(idx_base)
    if not _is_real_numeric(idx_base_array) or idx_base_array.size != 1 or idx_base_array.ravel()[0] not in (0, 1):
        raise ValueError('idx_base must be 0 or 1.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
