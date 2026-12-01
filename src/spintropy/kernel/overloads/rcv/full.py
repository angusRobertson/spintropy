"""
Converts an RCV sparse matrix into a full matrix. Syntax:

    a = full(a)

Parameters:

    a   - an RCV sparse matrix

Outputs:

    a   - a full (dense) numpy array

Note: the conversion is delegated - the sparse method builds the
      sparse form, and the private _full_matrix densifies it.

Note: the returned object is a dense array and no longer an RCV
      sparse matrix, so the syntax line above rebinds the name to
      a different type.

Translated from @rcv/full.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/full.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.sparse import sparse


def full(a: Rcv) -> np.ndarray:
    """Convert an RCV sparse matrix into a dense matrix.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    np.ndarray
        The dense matrix represented by the RCV object, of shape
        ``(a.num_rows, a.num_cols)``. Duplicate entries are summed by
        the sparse conversion this delegates to. The argument is not
        modified.
    """

    # Check consistency
    _grumble(a)

    # Delegate to scipy
    return _full_matrix(sparse(a))


# DIV: c21bcd52c8ab2d1af6df39
def _full_matrix(m: sps.spmatrix | np.ndarray) -> np.ndarray:
    """Densify a matrix, sparse or already full.

    Parameters
    ----------
    m : scipy.sparse matrix or np.ndarray
        The matrix produced by the sparse conversion.

    Returns
    -------
    np.ndarray
        A dense array holding the same values.
    """

    # Densify a sparse matrix
    if sps.issparse(m):
        return m.toarray()

    # Pass a matrix that is already full straight through
    # KEEP: 97cc8c136a69643d37cec5
    return np.asarray(m)


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for full.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
