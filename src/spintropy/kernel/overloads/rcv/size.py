"""
Returns the size of an RCV sparse matrix. Syntax:

    s = size(a, dim=None)

    nrows, ncols = size(a)

Parameters:

    a     - RCV sparse matrix

    dim   - optional dimension index

Outputs:

    s     - size vector, dimension length, or the two dimensions
            unpacked from the size vector

Note: the dimension index is 0 for rows and 1 for columns,
      matching numpy's axis numbering.

Note: every dimension past the second is a trailing singleton:
      any dim of 2 or more returns 1 rather than raising.

Note: the size vector is a list of two Python integers, so
      `nrows, ncols = size(a)` unpacks the two dimensions; with
      a dimension index the call returns a bare int.

Translated from @rcv/size.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/size.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv, _as_vector, _is_numeric, _is_real, _is_scalar


def size(
    a: Rcv,
    dim: int
    | float
    | complex
    | np.integer
    | np.floating
    | np.complexfloating
    | np.ndarray
    | sps.spmatrix
    | None = None,
) -> list[int] | int:
    """Return the size of the matrix represented by an RCV sparse matrix.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.
    dim : int or None, optional
        Dimension index, 0 for rows and 1 for columns. Any index of 2
        or more asks for a trailing singleton dimension and gets 1. If
        None, both dimensions are returned.

    Returns
    -------
    list or int
        ``[num_rows, num_cols]`` when dim is None, otherwise the length
        of the requested dimension.
    """

    # Check consistency
    _grumble(a, dim)

    # Report the dimensions of the matrix
    s: list[int] | int

    if dim is None:
        # Both dimensions, as a list of Python integers
        # DIV: c8e2849b8a6666e47737c9
        s = [int(a.num_rows), int(a.num_cols)]

    else:
        # The grumble has already established that this is an integer-valued scalar
        dim_idx = int(_as_vector(dim)[0])

        # Report the requested dimension, 0 for rows and 1 for columns
        # DIV: f6e287e47639ff04b64b05
        if dim_idx == 0:
            s = int(a.num_rows)
        elif dim_idx == 1:
            s = int(a.num_cols)
        else:
            # Every dimension past the second is a trailing singleton, not an error
            # KEEP: 133fcaa9c9ca7e9de9b2d5
            s = 1

    return s


def _grumble(
    a: Rcv,
    dim: int | float | complex | np.integer | np.floating | np.complexfloating | np.ndarray | sps.spmatrix | None,
) -> None:
    """Consistency enforcement for size.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    dim : int or None
        When supplied, must be a non-negative integer-valued real numeric scalar.
    """

    # The first argument must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the first argument must be an RCV sparse matrix.')

    # The dimension index is only checked when the caller supplied one
    if dim is not None:
        # Short-circuit in this order, because the later tests crash on the input the earlier ones reject
        # KEEP: edead055b2f1758106d3c9
        if (not _is_scalar(dim)) or (not _is_numeric(dim)) or (not _is_real(dim)):
            raise ValueError('dimension index must be a non-negative integer scalar.')

        # Only a real numeric scalar can be tested for finiteness and integrality
        value = _as_vector(dim)[0]
        if (not np.isfinite(value)) or (value < 0) or (np.mod(value, 1) != 0):
            raise ValueError('dimension index must be a non-negative integer scalar.')
