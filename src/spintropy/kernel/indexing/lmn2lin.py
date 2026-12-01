"""
Converts L,M,N indices of Wigner D functions into linear indices. In
the linear indexing convention, Wigner D functions are listed in the
order of increasing L rank. Within each L, the functions are listed
in the order of decreasing left index M, and, for each M, in the
order of decreasing N index. Zero-based counting is used:

                    (L=0, M=0, N=0)  -> I=0
                    (L=1, M=1, N=1)  -> I=1
                    (L=1, M=1, N=0)  -> I=2, et cetera...

Syntax:

                        idx = lmn2lin(ang_mom, left_proj, right_proj)

Parameters:

    ang_mom    - ranks of Wigner D functions

    left_proj  - row indices of Wigner D functions

    right_proj - column indices of Wigner D functions

Outputs:

    idx        - linear indices of Wigner D functions, with
                 idx=0 corresponding to L=0, M=0, N=0.

Translated from lmn2lin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lmn2lin.m

"""

from __future__ import annotations

import numpy as np


def lmn2lin(
    ang_mom: int | np.ndarray,
    left_proj: int | np.ndarray,
    right_proj: int | np.ndarray,
) -> int | np.ndarray:
    """Converts (L, M, N) Wigner D function indices to linear indices.

    Maps angular momentum rank L, left projection M, and right
    projection N to a single linear index using zero-based counting.
    Functions are ordered by increasing rank, then decreasing M,
    then decreasing N within each (L, M) pair.

    Parameters
    ----------
    ang_mom : int or numpy.ndarray
        Ranks of the Wigner D functions (non-negative integers).

    left_proj : int or numpy.ndarray
        Row indices (M) of the Wigner D functions (|M| <= L).

    right_proj : int or numpy.ndarray
        Column indices (N) of the Wigner D functions (|N| <= L).

    Returns
    -------
    int or numpy.ndarray
        Linear indices of the Wigner D functions (0-based).
    """

    # Check consistency
    _grumble(ang_mom, left_proj, right_proj)

    # Get the zero-based linear index
    # DIV: 1d6b2bfb0635dca8e6944c
    idx = ang_mom * (4 * ang_mom**2 + 6 * (ang_mom - left_proj) + 5) // 3 - left_proj - right_proj

    return idx


def _grumble(
    ang_mom: int | np.ndarray,
    left_proj: int | np.ndarray,
    right_proj: int | np.ndarray,
) -> None:
    """Input validation for lmn2lin.

    Parameters
    ----------
    ang_mom : int or numpy.ndarray
        Ranks of the Wigner D functions.

    left_proj : int or numpy.ndarray
        Row indices (M) of the Wigner D functions.

    right_proj : int or numpy.ndarray
        Column indices (N) of the Wigner D functions.
    """

    # Convert to arrays for uniform validation
    ang_mom_arr = np.atleast_1d(np.asarray(ang_mom))
    left_proj_arr = np.atleast_1d(np.asarray(left_proj))
    right_proj_arr = np.atleast_1d(np.asarray(right_proj))

    # Check that inputs are real integers
    if not np.issubdtype(ang_mom_arr.dtype, np.integer):
        if not (
            np.issubdtype(ang_mom_arr.dtype, np.floating)
            and np.all(np.isfinite(ang_mom_arr) & (ang_mom_arr == np.floor(ang_mom_arr)))
        ):
            raise ValueError('all elements of the inputs must be real integers.')
    if not np.issubdtype(left_proj_arr.dtype, np.integer):
        if not (
            np.issubdtype(left_proj_arr.dtype, np.floating)
            and np.all(np.isfinite(left_proj_arr) & (left_proj_arr == np.floor(left_proj_arr)))
        ):
            raise ValueError('all elements of the inputs must be real integers.')
    if not np.issubdtype(right_proj_arr.dtype, np.integer):
        if not (
            np.issubdtype(right_proj_arr.dtype, np.floating)
            and np.all(np.isfinite(right_proj_arr) & (right_proj_arr == np.floor(right_proj_arr)))
        ):
            raise ValueError('all elements of the inputs must be real integers.')

    # Check that M projections do not exceed ranks
    if np.any(np.abs(left_proj_arr) > ang_mom_arr):
        raise ValueError('unacceptable M projection number.')

    # Check that N projections do not exceed ranks
    if np.any(np.abs(right_proj_arr) > ang_mom_arr):
        raise ValueError('unacceptable N projection number.')

    # Check that ranks are non-negative
    if np.any(ang_mom_arr < 0):
        raise ValueError('unacceptable Wigner function rank.')

    # Check that array dimensions match
    if ang_mom_arr.shape != left_proj_arr.shape or ang_mom_arr.shape != right_proj_arr.shape:
        raise ValueError('array dimensions are inconsistent.')
