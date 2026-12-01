"""
Converts L,M indexing of spin states into linear indexing. In
the linear indexing convention, spin states are listed in the
order of increasing L rank, and, within ranks, in the order of
decreasing M projection. Zero base counting is used:

                 (L=0,M=0) -> I=0
                 (L=1,M=1) -> I=1
                 (L=1,M=0) -> I=2, et cetera...

Syntax:

    idx = lm2lin(ang_mom, proj)

Parameters:

    ang_mom  - ranks of the spin states

    proj     - projections of the spin states

Outputs:

    idx      - linear indices of spin states, with
               idx=0 corresponding to L=0, M=0.

Translated from lm2lin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lm2lin.m

"""

from __future__ import annotations

import numpy as np


def lm2lin(
    ang_mom: int | np.integer | np.ndarray,
    proj: int | np.integer | np.ndarray,
) -> int | np.ndarray:
    """Converts (L, M) angular momentum quantum numbers to linear indices.

    Maps angular momentum rank L and projection M to a single linear
    index using zero-based counting. States are ordered by increasing
    rank, and within each rank by decreasing projection.

    Parameters
    ----------
    ang_mom : int or numpy.ndarray
        Ranks of the spin states (non-negative integers).

    proj : int or numpy.ndarray
        Projections of the spin states (integers with |M| <= L).

    Returns
    -------
    int or numpy.ndarray
        Linear indices of the spin states (0-based).
    """

    # Check consistency
    _grumble(ang_mom, proj)

    # Get the linear index
    idx = ang_mom**2 + ang_mom - proj

    return idx


def _grumble(
    ang_mom: int | np.integer | np.ndarray,
    proj: int | np.integer | np.ndarray,
) -> None:
    """Input validation for lm2lin.

    Parameters
    ----------
    ang_mom : int or numpy.ndarray
        Ranks of the spin states.

    proj : int or numpy.ndarray
        Projections of the spin states.
    """

    # Convert to arrays for uniform validation
    ang_mom_arr = np.atleast_1d(np.asarray(ang_mom))
    proj_arr = np.atleast_1d(np.asarray(proj))

    # Check that inputs are real integers
    if not np.issubdtype(ang_mom_arr.dtype, np.integer):
        if not (
            np.issubdtype(ang_mom_arr.dtype, np.floating)
            and np.all(np.isfinite(ang_mom_arr) & (ang_mom_arr == np.floor(ang_mom_arr)))
        ):
            raise ValueError('all elements of the inputs must be real integers.')
    if not np.issubdtype(proj_arr.dtype, np.integer):
        if not (
            np.issubdtype(proj_arr.dtype, np.floating)
            and np.all(np.isfinite(proj_arr) & (proj_arr == np.floor(proj_arr)))
        ):
            raise ValueError('all elements of the inputs must be real integers.')

    # Check that projections do not exceed ranks
    if np.any(np.abs(proj_arr) > ang_mom_arr):
        raise ValueError('unacceptable projection number.')

    # Check that ranks are non-negative
    if np.any(ang_mom_arr < 0):
        raise ValueError('unacceptable total angular momentum.')

    # Check that array dimensions match
    if ang_mom_arr.shape != proj_arr.shape:
        raise ValueError('array dimensions are inconsistent.')
