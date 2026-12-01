"""
Converts linear indices of Wigner D functions into L,M,N indices. In
the linear indexing convention, Wigner D functions are listed in the
order of increasing L rank. Within each L, the functions are listed
in the order of decreasing left index M, and, for each M, in the
order of decreasing N index. Zero-based counting is used:

                    I=0 -> (L=0, M=0, N=0)
                    I=1 -> (L=1, M=1, N=1)
                    I=2 -> (L=1, M=1, N=0), et cetera...

Syntax:

                        (ang_mom, left_proj, right_proj) = lin2lmn(idx)

Parameters:

    idx        - linear indices of Wigner D functions, with
                 idx=0 corresponding to L=0, M=0, N=0.

Outputs:

    ang_mom    - ranks of Wigner D functions

    left_proj  - row indices of Wigner D functions

    right_proj - column indices of Wigner D functions

Translated from lin2lmn.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lin2lmn.m

"""

from __future__ import annotations

import numpy as np

from spintropy import lmn2lin


def lin2lmn(idx: int | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts linear indices to (L, M, N) Wigner D function indices.

    Maps a single linear index (zero-based) back to angular momentum
    rank L, left projection M, and right projection N. This is the
    inverse of lmn2lin.

    Parameters
    ----------
    idx : int or numpy.ndarray
        Linear indices of Wigner D functions (non-negative integers,
        0-based).

    Returns
    -------
    tuple of (int or numpy.ndarray, int or numpy.ndarray, int or numpy.ndarray)
        (ang_mom, left_proj, right_proj) -- ranks, row indices, and
        column indices of the Wigner D functions.
    """

    # Check consistency
    _grumble(idx)

    # Convert to 1-based indexing for the cubic equation solver
    # DIV: 2ec47952ac0bf295a1b201
    idx_1based = np.asarray(idx) + 1

    # Take an integer index as a float, so that the cubic's square cannot wrap
    # DIV: a8a01b2581c25498cc0dcc
    idx_cubic = idx_1based.astype(float) if np.issubdtype(idx_1based.dtype, np.integer) else idx_1based

    # Solve the cubic equation for L
    big_root = (27 * idx_cubic + np.sqrt(729 * idx_cubic**2 - 3)) ** (1.0 / 3.0)
    ang_mom = np.ceil((3 ** (1.0 / 3.0) + big_root**2) / (2 * (3 ** (2.0 / 3.0)) * big_root) - 1).astype(int)

    # Get the left index
    rank_page_position = idx_1based - (4 * ang_mom**3 - ang_mom) // 3 - 1
    left_proj = ang_mom - np.trunc(rank_page_position / (2 * ang_mom + 1)).astype(int)

    # Get the right index
    right_proj = ang_mom + (2 * ang_mom + 1) * (ang_mom - left_proj) - rank_page_position

    # Make sure the conversion is correct
    if np.any(lmn2lin(ang_mom, left_proj, right_proj) != idx):
        raise RuntimeError('IEEE arithmetic breakdown, please contact the developer.')

    return ang_mom, left_proj, right_proj


def _grumble(idx: int | np.ndarray) -> None:
    """Input validation for lin2lmn.

    Parameters
    ----------
    idx : int or numpy.ndarray
        Linear indices of Wigner D functions.
    """

    # Convert to array for uniform validation
    idx_arr = np.atleast_1d(np.asarray(idx))

    # Check that input contains non-negative real integers
    if not np.issubdtype(idx_arr.dtype, np.integer):
        if not (np.issubdtype(idx_arr.dtype, np.floating) and np.all(idx_arr == np.floor(idx_arr))):
            raise ValueError('all elements of the input array must be non-negative integers.')
    if np.any(idx_arr < 0):
        raise ValueError('all elements of the input array must be non-negative integers.')
