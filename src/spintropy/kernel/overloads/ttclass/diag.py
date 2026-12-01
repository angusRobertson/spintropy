"""
Mimics the diag behaviour for tensor train matrix. Syntax:

    tt = diag(tt)

Parameters:

    tt - a tensor train representation of a matrix

Outputs:

    tt - if the input is a square matrix, returns a
         vector by computing diag of every core; if
         the input is a vector (one mode size is
         ones), returns a diagonal matrix

Translated from @ttclass/diag.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/diag.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def diag(tt: TtClass) -> TtClass:
    """Extract diagonal or build diagonal tensor train.

    If the input is a square TT matrix, returns a TT vector
    containing the diagonal. If the input is a TT vector (one
    mode size is all ones), returns a TT diagonal matrix.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The diagonal vector or diagonal matrix tensor train.
    """
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    tt = copy.deepcopy(tt)

    # Read tensor train sizes and ranks
    ncores = len(tt.cores)
    ntrains = len(tt.cores[0]) if ncores > 0 else 0
    r = ranks(tt)
    sz = sizes(tt)

    # Decide the dimensions
    if np.all(sz[:, 0] == 1) or np.all(sz[:, 1] == 1):
        # Vector on input, diagonal matrix on output
        for n in range(ntrains):
            for k in range(ncores):
                vector_core = tt.cores[k][n]
                matrix_size = max(sz[k, 0], sz[k, 1])
                matrix_core = np.zeros((r[k, n], matrix_size, matrix_size, r[k + 1, n]), dtype=vector_core.dtype)
                for p in range(r[k, n]):
                    for q in range(r[k + 1, n]):
                        vec = vector_core[p, :, :, q].reshape(sz[k, 0], sz[k, 1])
                        matrix_core[p, :, :, q] = np.diag(vec.ravel())
                tt.cores[k][n] = matrix_core

    else:
        # Matrix on input, column vector on output
        if np.all(sz[:, 0] == sz[:, 1]):
            for n in range(ntrains):
                for k in range(ncores):
                    matrix_core = tt.cores[k][n]
                    vector_size = min(sz[k, 0], sz[k, 1])
                    vector_core = np.zeros((r[k, n], vector_size, 1, r[k + 1, n]), dtype=matrix_core.dtype)
                    for p in range(r[k, n]):
                        for q in range(r[k + 1, n]):
                            mat = matrix_core[p, :, :, q].reshape(sz[k, 0], sz[k, 1])
                            vector_core[p, :, 0, q] = np.diag(mat)
                    tt.cores[k][n] = vector_core
        else:
            raise ValueError('Input should be either a square matrix or a vector.')

    return tt
