"""
Converts linear indexing of spin states into L,M indexing. In
the linear indexing convention, spin states are listed in the
order of increasing L rank, and, within ranks, in the order of
decreasing M projection. Zero base counting is used:

                 I=0 -> (L=0,M=0)
                 I=1 -> (L=1,M=1)
                 I=2 -> (L=1,M=0), et cetera...

Syntax:

    ang_mom, proj = lin2lm(idx)

Parameters:

    idx      - linear indices of spin states, with
               idx=0 corresponding to L=0, M=0.

Outputs:

    ang_mom  - ranks of the spin states

    proj     - projections of the spin states

Translated from lin2lm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lin2lm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lm2lin


def lin2lm(idx: int | np.integer | np.ndarray | sps.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Converts linear indices to (L, M) angular momentum quantum numbers.

    Maps a single linear index (zero-based) back to angular momentum
    rank L and projection M. This is the inverse of lm2lin.

    Parameters
    ----------
    idx : int, numpy.ndarray, or scipy.sparse matrix
        Linear indices of spin states (non-negative integers, 0-based).

    Returns
    -------
    tuple of (int or numpy.ndarray, int or numpy.ndarray)
        (ang_mom, proj) -- ranks and projections of the spin states.
    """

    # Densify sparse matrices
    if sps.issparse(idx):
        idx = np.asarray(idx.toarray())

    # Check consistency
    _grumble(idx)

    # Ensure float dtype for sqrt operations
    idx = np.asarray(idx, dtype=float)

    # Get the ranks and projections
    ang_mom = np.trunc(np.sqrt(idx)).astype(int)
    proj = (ang_mom**2 + ang_mom - idx).astype(int)

    # Make sure the conversion is correct
    if np.any(lm2lin(ang_mom, proj) != idx):
        raise RuntimeError('IEEE arithmetic breakdown, please contact the developer.')

    return ang_mom, proj


def _grumble(idx: int | np.integer | np.ndarray) -> None:
    """Input validation for lin2lm.

    Parameters
    ----------
    idx : int or numpy.ndarray
        Linear indices of spin states.
    """

    # Convert to array for uniform validation
    idx_arr = np.atleast_1d(np.asarray(idx))

    # Check that input contains non-negative real integers
    if not np.issubdtype(idx_arr.dtype, np.integer):
        if not (np.issubdtype(idx_arr.dtype, np.floating) and np.all(idx_arr == np.floor(idx_arr))):
            raise ValueError('all elements of the input array must be non-negative integers.')
    if np.any(idx_arr < 0):
        raise ValueError('all elements of the input array must be non-negative integers.')
