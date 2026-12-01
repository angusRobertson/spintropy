"""
Element access for the tensor train class. Implements tt[i, j]
to extract matrix elements from the tensor train representation.
Syntax:

    answer = subsref(ttrain, key)

Parameters:

    ttrain - tensor train object

    key    - a two-element tuple (i, j) of zero-based row
             and column indices

Outputs:

    answer - the requested matrix element, scalar

Translated from @ttclass/subsref.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/subsref.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def subsref(ttrain: TtClass, key: tuple[int, int]) -> complex:
    """Extract a matrix element from a tensor train.

    Computes tt[i, j] by multiplying up the core slices.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.
    key : tuple of int
        A pair (i, j) specifying the row and column indices
        (0-based).

    Returns
    -------
    complex
        The matrix element tt[i, j].
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Validate the key
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError('exactly two indices required to evaluate tt[i, j] element')
    if not np.isscalar(key[0]) or not np.isscalar(key[1]):
        raise ValueError('advanced indexing is not implemented for tensor trains.')

    # Get mode sizes
    siz = sizes(ttrain)

    # Check consistency
    _grumble(key[0], key[1], siz)

    row_idx = int(key[0])
    col_idx = int(key[1])

    # Convert linear indices to per-core subscripts
    ind = _ind2sub(siz[:, 0], row_idx)
    jnd = _ind2sub(siz[:, 1], col_idx)

    # Multiply up the tensor train
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0

    answer = 0.0
    for n in range(ntrains):
        # Start from the last core
        x = ttrain.cores[ncores - 1][n][:, ind[ncores - 1], jnd[ncores - 1], :]
        for k in range(ncores - 2, -1, -1):
            x = ttrain.cores[k][n][:, ind[k], jnd[k], :] @ x
        answer = answer + ttrain.coeff[n] * x[0, 0]

    return answer


def _grumble(row_ind: object, col_ind: object, siz: np.ndarray) -> None:
    """Consistency enforcement for the two element subscripts.

    Parameters
    ----------
    row_ind, col_ind : object
        The candidate row and column subscripts, zero-based.
    siz : np.ndarray
        Mode sizes, shape (d, 2).
    """

    if not _is_index(row_ind):
        raise ValueError('row index must be a positive integer not exceeding flintmax.')
    if not _is_index(col_ind):
        raise ValueError('column index must be a positive integer not exceeding flintmax.')
    leftover = int(row_ind)
    for n in range(siz.shape[0]):
        leftover = leftover // int(siz[n, 0])
    if leftover > 0:
        raise ValueError('row index must be a positive integer within matrix dimensions.')
    leftover = int(col_ind)
    for n in range(siz.shape[0]):
        leftover = leftover // int(siz[n, 1])
    if leftover > 0:
        raise ValueError('column index must be a positive integer within matrix dimensions.')


def _is_index(ind: object) -> bool:
    """Return True for a real, integer-valued, non-negative subscript."""

    # Booleans count, as the integers 0 and 1
    if not isinstance(ind, (bool, np.bool_, int, float, np.integer, np.floating)):
        return False
    return bool((ind % 1 == 0) and (ind >= 0))


def _ind2sub(siz: np.ndarray, ind: int) -> list[int]:
    """Convert a linear index to per-core subscripts (0-based).

    Parameters
    ----------
    siz : np.ndarray
        Mode sizes, shape (d,).
    ind : int
        The linear index (0-based).

    Returns
    -------
    list of int
        Per-core subscripts (0-based).
    """
    d = len(siz)
    ivec = [0] * d
    for k in range(d - 1, -1, -1):
        ivec[k] = ind % siz[k]
        ind = ind // siz[k]
    return ivec
