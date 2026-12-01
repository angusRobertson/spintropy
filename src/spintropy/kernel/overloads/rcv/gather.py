"""
Gathers an RCV sparse matrix from GPU. Syntax:

    a = gather(a)

Parameters:

    a   - an RCV sparse matrix

Outputs:

    a   - the same matrix with data stored on the CPU

Note: the three arrays behind an RCV object are always host-
      resident, so nothing is moved here and only the residency
      flag is cleared.

Translated from @rcv/gather.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/gather.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.rcv import Rcv


def gather(a: Rcv) -> Rcv:
    """Bring an RCV sparse matrix back to the host.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    Rcv
        The same matrix, with its three arrays on the host and its
        residency flag cleared.
    """

    # Check consistency
    _grumble(a)

    # Take a private copy, so that the caller's object is left alone
    # KEEP: 63c0608c6ffe6fb0370f1c
    a = a.copy()

    # Gather to CPU
    # GAP: e90cb7b8bd8516b1fd5de7
    if a.is_gpu:
        a.row = _gather_array(a.row)
        a.col = _gather_array(a.col)
        a.val = _gather_array(a.val)
        a.is_gpu = False

    return a


# DIV: bb1394f54fb342c7a39336
def _gather_array(array: np.ndarray) -> np.ndarray:
    """Return a host-resident array as it is, since nothing needs moving.

    Parameters
    ----------
    array : np.ndarray
        One of the three arrays of an RCV object, always host-resident.

    Returns
    -------
    np.ndarray
        The same array, unchanged.
    """

    return array


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for gather.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
