"""
Hessian reordering function. The waveforms on different channels are assumed
to be stored in the rows of the input array. The Hessian elements correspond
to the elements of the waveform array ordered as:

                 [X1 Y1 Z1 X2 Y2 Z2 ... Xn Yn Zn]

where X,Y,Z are different control channels and the index enumerates the time
discretization points. Gradient dimensions and element order are the same as
the input waveform dimensions and element order. Elements of the Hessian are
reordered as to correspond to the waveform array:

              [X1 X2 ... Xn Y1 Y2 ... Yn Z1 Z2 ... Zn]

interchanging the order from controls then time point to time point then
controls, or vice versa.

Syntax:

    hess = hess_reorder(hess, K, N)

Parameters:

    hess  - the old Hessian matrix to be reordered, currently ordered
            K first then N.

    K     - the first ordered variable of the old Hessian, number of
            control channels in the example above.

    N     - the second ordered variable of the old Hessian, number
            of time points in the example above.

Output:

    hess  - reordered Hessian with N first then K.

Translated from hess_reorder.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hess_reorder.m

"""

from __future__ import annotations

import numpy as np


def hess_reorder(hess: np.ndarray, K: int, N: int) -> np.ndarray:
    """Reorder a Hessian matrix between (controls, time) and (time, controls)
    orderings.

    Parameters
    ----------
    hess : np.ndarray
        Square Hessian matrix of size (K*N, K*N).
    K : int
        First ordered variable dimension (e.g. number of control channels).
    N : int
        Second ordered variable dimension (e.g. number of time points).

    Returns
    -------
    np.ndarray
        Reordered Hessian matrix of size (K*N, K*N).
    """
    # Check consistency
    _grumble(hess, K, N)

    # The grumble admits a whole-valued float, so take both counts as integers
    K = int(K)
    N = int(N)

    # Do the reordering, with column-major reshapes in which the first dimension varies fastest
    hess = hess.reshape((K, N, K, N), order='F')
    hess = hess.transpose((1, 0, 3, 2))
    hess = hess.reshape((N * K, N * K), order='F')

    return hess


def _grumble(hess: np.ndarray, dim1: int, dim2: int) -> None:
    """Consistency enforcement."""
    if not _positive_whole(dim1) or not _positive_whole(dim2):
        raise ValueError('K and N must be positive integers.')
    if not isinstance(hess, np.ndarray) or hess.ndim != 2 or hess.shape != (dim1 * dim2, dim1 * dim2):
        raise ValueError('hess must be a (K*N)x(K*N) matrix.')


def _positive_whole(value: object) -> bool:
    """True for a real number of at least one with no fractional part."""

    # A bool is not a number, though `bool` subclasses `int`
    if isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return bool(value >= 1) and float(value) % 1 == 0
