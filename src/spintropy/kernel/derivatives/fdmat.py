"""
Returns arbitrary-order central finite-difference differentiation
matrices (sparse) with unit grid point spacing.

Syntax:

    D = fdmat(dim, nstenc, order, boundary='pbc')

Parameters:

    dim       - dimension of the column vector to be
                differentiated

    nstenc    - number of points in the finite diffe-
                rence stencil

    order     - order of the derivative required

    boundary  - 'wall' fills the edges with sided
                finite difference schemes, 'pbc'
                assumes periodic boundaries. The
                default is 'pbc'.

Outputs:

    D      - finite difference differentiation matrix

Translated from fdmat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdmat.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fdweights


def fdmat(
    dim: int,
    nstenc: int,
    order: int,
    boundary: str = 'pbc',
) -> sps.spmatrix:
    """Returns finite-difference differentiation matrix (sparse)."""

    # Check consistency
    _grumble(dim, nstenc, order, boundary)

    # The grumble admits whole-number floats, but sizes and ranges need integers
    dim = int(dim)
    nstenc = int(nstenc)
    order = int(order)

    # Preallocate the answer as a sparse LIL matrix for efficient row assignment
    D = sps.lil_matrix((dim, dim))

    # Decide the filling procedure
    if boundary == 'wall':
        # Edges filled with sided schemes
        half = (nstenc - 1) // 2
        for n in range(half):
            # Weights at point n+1 of the grid 1..nstenc
            w = fdweights(n + 1, np.arange(1, nstenc + 1), order)

            # Grow the matrix where the stencil reaches past its end
            D.resize((max(D.shape[0], n + 1), max(D.shape[1], nstenc)))
            D[n, 0:nstenc] = w[-1, :]

            # Symmetric fill at the end (with sign flip for odd orders), counted from the current size
            D[D.shape[0] - n - 1, (D.shape[1] - nstenc) : D.shape[1]] = ((-1) ** order) * w[-1, ::-1]

        # Middle filled with centered schemes
        stencil = np.arange((1 - nstenc) // 2, (nstenc - 1) // 2 + 1)
        w = fdweights(0, stencil, order)
        for n in range(half, dim - half):
            D[n, stencil + n] = w[-1, :]

    elif boundary == 'pbc':
        # Wraparound fill with centered schemes
        stencil = np.arange((1 - nstenc) // 2, (nstenc - 1) // 2 + 1)
        w = fdweights(0, stencil, order)
        for n in range(dim):
            cols = (stencil + n) % dim
            D[n, cols] = w[-1, :]

    else:
        # Complain and bomb out
        raise ValueError('unknown boundary type.')

    # Convert to CSC for efficient arithmetic
    D = D.tocsc()

    return D


def _grumble(
    dim: int,
    nstenc: int,
    order: int,
    boundary: str,
) -> None:
    """Input validation for fdmat."""

    if dim < 1 or nstenc < 1 or order < 1 or dim != int(dim) or nstenc != int(nstenc) or order != int(order):
        raise ValueError('all input parameters must be positive integers.')

    if dim < 3:
        raise ValueError('minimum differentiation matrix dimension is 3.')

    if nstenc % 2 != 1:
        raise ValueError('the number of stencil points must be odd.')

    if order >= nstenc:
        raise ValueError('derivative order must be smaller than the stencil size.')

    if not isinstance(boundary, str):
        raise ValueError('the boundary parameter must be a string.')


# We may eventually come to realize that chastity
# is no more a virtue than malnutrition.
#
# Alex Comfort
