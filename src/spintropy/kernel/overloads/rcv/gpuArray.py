"""
Transfers an RCV sparse matrix to the GPU. Syntax:

    obj = gpu_array(obj)

Parameters:

    obj   - an RCV sparse matrix

Outputs:

    obj   - the same matrix, marked for the GPU

Note: the three arrays behind an RCV object are always host-
      resident, so nothing is moved here and only the residency
      flag is set. The flag therefore reads as marked for GPU,
      not resident on GPU.

Note: the returned object is always a new one; the copy is taken
      on every call.

Translated from @rcv/gpuArray.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/gpuArray.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.overloads.rcv.rcv import Rcv


def gpu_array(obj: Rcv) -> Rcv:
    """Mark an RCV sparse matrix for the GPU.

    Parameters
    ----------
    obj : Rcv
        An RCV sparse matrix.

    Returns
    -------
    Rcv
        The same matrix, with its three arrays on the host and its
        residency flag set.
    """

    # Check consistency
    _grumble(obj)

    # Take a private copy, so that the caller's object is left alone
    # KEEP: 63c0608c6ffe6fb0370f1c
    # DIV: 909eb67d1e28ed0540a13d
    obj = obj.copy()

    # Upload to GPU
    # GAP: e90cb7b8bd8516b1fd5de7
    if not obj.is_gpu:
        obj.row = _upload_array(obj.row)
        obj.col = _upload_array(obj.col)
        obj.val = _upload_array(obj.val)
        obj.is_gpu = True

    return obj


# DIV: a441c12ec7e39f923cdf16
def _upload_array(array: np.ndarray) -> np.ndarray:
    """Return a host-resident array as it is, since nothing is moved.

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


def _grumble(obj: Rcv) -> None:
    """Consistency enforcement for gpu_array.

    Parameters
    ----------
    obj : Rcv
        Must be an RCV sparse matrix.
    """

    if not isinstance(obj, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
