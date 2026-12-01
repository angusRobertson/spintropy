"""
Bosonic monomial expansion of specific bosonic energy level
projectors. Syntax:

    (states, coeffs) = enlev2bm(nlevels, lvl_num)

Parameters:

    nlevels - number of energy levels in the mode,
              a positive integer

    lvl_num - energy level number, counting from the
              empty mode state upwards

Outputs:

    states  - states, in the Spinach BM basis indexing,
              that contribute to the operator in question;
              use lin2kq to convert to K,Q bosonic
              monomial indices

    coeffs  - coefficients with which the BMs enter
              the linear combination

Translated from enlev2bm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=enlev2bm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import oper2bm


def enlev2bm(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
    lvl_num: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expands a bosonic energy level projector over monomials.

    Parameters
    ----------
    nlevels : int
        Number of energy levels in the mode (positive integer).
        A size-one array is accepted.

    lvl_num : int
        Energy level number, counting from the empty mode state
        upwards and starting at ONE.
        A size-one array is accepted.

    Returns
    -------
    states : ndarray
        Zero-based Spinach BM linear indices contributing to the
        operator. Use lin2kq to convert to (K, Q) indices.

    coeffs : ndarray
        Complex coefficients with which the BMs enter the linear
        combination, aligned with states.
    """

    # Check consistency, then take both arguments as plain integers so that
    # a size-one array never reaches the shape or the subscript
    _grumble(nlevels, lvl_num)
    nlevels = int(np.asarray(nlevels).item())
    lvl_num = int(np.asarray(lvl_num).item())

    # Energy level projector
    # DIV: 7368969baf07f5717becec
    p = np.zeros((nlevels, nlevels))
    p[lvl_num - 1, lvl_num - 1] = 1.0

    # Bosonic monomial expansion
    return oper2bm(p)


def _grumble(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
    lvl_num: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for enlev2bm inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive integer.

    lvl_num : int
        Must be a real scalar between 1 and nlevels inclusive.
    """

    # nlevels must be a real numeric scalar of at least one level, a
    # size-one array included
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive integer.')
    nlevels_array = np.asarray(nlevels)
    if not _is_real_numeric(nlevels_array) or nlevels_array.size != 1:
        raise ValueError('nlevels must be a positive integer.')
    nlevels_value = nlevels_array.ravel()[0]
    if nlevels_value < 1:
        raise ValueError('nlevels must be a positive integer.')

    # Both arguments size or subscript the projector, so neither may be a
    # fraction that would be floored on the way in, nor non-finite
    # DIV: 9e5b8cd7df00d1f970c2a2
    if not np.isfinite(nlevels_value) or nlevels_value != int(nlevels_value):
        raise ValueError('nlevels must be a positive integer.')

    # lvl_num must be a real numeric scalar naming an existing level
    if not isinstance(lvl_num, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('the specified bosonic energy level does not exist.')
    lvl_num_array = np.asarray(lvl_num)
    if not _is_real_numeric(lvl_num_array) or lvl_num_array.size != 1:
        raise ValueError('the specified bosonic energy level does not exist.')
    lvl_num_value = lvl_num_array.ravel()[0]
    if lvl_num_value < 1 or lvl_num_value > nlevels_value:
        raise ValueError('the specified bosonic energy level does not exist.')
    # DIV: 9e5b8cd7df00d1f970c2a2
    if not np.isfinite(lvl_num_value) or lvl_num_value != int(lvl_num_value):
        raise ValueError('the specified bosonic energy level does not exist.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
