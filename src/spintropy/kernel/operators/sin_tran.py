"""
Single transition operators, spanning the space of matri-
ces of the specified dimension. The set is returned as a
list of sparse matrices using serpentine indexing where
the position in the list maps in the following way to the
location of the single non-zero:

    (1)  (3)   (6)   (10)
    (2)  (5)   (9)   (13)
    (4)  (8)   (12)  (15)
    (7)  (11)  (14)  (16)

and likewise for larger matrices. The numbers above count
from one; the returned list is indexed from zero, so sub-
tract one from every number above. Syntax:

    A = sin_tran(dim)

Parameters:

    dim - dimension of the matrices

Outputs:

    A   - a list of matrices, structured
          as described above; matrices are
          returned as complex to avoid ex-
          pensive reallocations later

Translated from sin_tran.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sin_tran.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2kq


def sin_tran(dim: int | float | np.integer | np.floating | np.ndarray) -> list:
    """Single transition operators spanning the space of dim x dim matrices.

    Parameters
    ----------
    dim : int
        Dimension of the matrices (positive integer). A size-one array is
        accepted.

    Returns
    -------
    a : list
        A list of dim**2 sparse complex matrices, each carrying exactly one
        non-zero unit element, ordered by the serpentine index.
    """

    # Check consistency, then take the dimension as a plain integer so that
    # a size-one array never reaches the loop bounds or the matrix builder
    _grumble(dim)
    dim = int(np.asarray(dim).item())

    # Empty array
    a: list = [None] * dim**2

    # Fill the array
    # DIV: 71be594bb5e4e95284415c
    for n in range(1, dim**2 + 1):
        # Unit element indices, asked for in the 1-based convention
        # DIV: 10412cd50731d2edb3300f
        k, q = lin2kq(dim, n, 1)

        # Reduce the size-one outputs to plain integers
        k = int(np.asarray(k).item())
        q = int(np.asarray(q).item())

        # Matrix construction, complex from the start
        # DIV: 6ed65604cb60759da33eef
        a[n - 1] = sps.csc_matrix((np.ones(1, dtype=complex), ([k - 1], [q - 1])), shape=(dim, dim))

    return a


def _grumble(dim: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for sin_tran inputs.

    Parameters
    ----------
    dim : int
        Must be a positive real integer.
    """

    # dim must be a real numeric scalar, a size-one array included
    if not isinstance(dim, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('dim must be a positive real integer.')
    array = np.asarray(dim)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('dim must be a positive real integer.')

    # dim must be a finite whole number, and the matrices must have at least one row
    value = array.ravel()[0]
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError('dim must be a positive real integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so a complex array with a zero
    imaginary part is not real, and a boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
