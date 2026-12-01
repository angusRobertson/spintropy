"""
Returns a finite-difference representation of the Laplacian for an
array with a user-specified finite difference stencil size. The resulting
operator is a sparse matrix designed to act on the vectorisation of the
array. The dimensions of the array are assumed to be ordered as [X Y Z].

Syntax:

    L = fdlap(dims, extents, nstenc)

Parameters:

    dims    -  a one-element, two-element, or three-element
               vector specifying the number of discretisation
               points in each dimension of the 1D, 2D, or 3D
               array of data that the operator will be acting
               on, ordered as [X Y Z].

    extents -  a one-element, two-element, or three-element
               vector specifying the size of each dimension
               of the array, ordered as [X Y Z].

    nstenc  -  number of finite-difference stencil points for
               the finite-difference approximation; periodic
               boundary conditions are used

Outputs:

    L       -  a sparse matrix designed to act on the vectori-
               zation of the array. The dimensions are assumed
               to be ordered as [X Y Z].

Translated from fdlap.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdlap.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fdmat


def fdlap(
    dims: np.ndarray,
    extents: np.ndarray,
    nstenc: int,
) -> sps.spmatrix:
    """Returns a finite-difference Laplacian operator (sparse)."""

    # Check consistency
    _grumble(dims, extents, nstenc)

    # Ensure numpy arrays
    dims = np.asarray(dims).ravel()
    extents = np.asarray(extents).ravel()

    ndims = len(dims)

    if ndims == 1:
        # Get differentiation matrices
        Dxx = fdmat(int(dims[0]), nstenc, 2)

        # Normalize differentiation matrices
        Dxx = (dims[0] / extents[0]) ** 2 * Dxx

        # Compute the Laplacian
        L = Dxx

    elif ndims == 2:
        # Get differentiation matrices
        Dxx = fdmat(int(dims[0]), nstenc, 2)
        Dyy = fdmat(int(dims[1]), nstenc, 2)

        # Normalize differentiation matrices
        Dxx = (dims[0] / extents[0]) ** 2 * Dxx
        Dyy = (dims[1] / extents[1]) ** 2 * Dyy

        # Compute the Laplacian
        L = sps.kron(Dyy, sps.eye(int(dims[0])), format='csc') + sps.kron(sps.eye(int(dims[1])), Dxx, format='csc')

    elif ndims == 3:
        # Get differentiation matrices
        Dxx = fdmat(int(dims[0]), nstenc, 2)
        Dyy = fdmat(int(dims[1]), nstenc, 2)
        Dzz = fdmat(int(dims[2]), nstenc, 2)

        # Normalize differentiation matrices
        Dxx = (dims[0] / extents[0]) ** 2 * Dxx
        Dyy = (dims[1] / extents[1]) ** 2 * Dyy
        Dzz = (dims[2] / extents[2]) ** 2 * Dzz

        # Compute the Laplacian
        L = (
            sps.kron(sps.kron(Dzz, sps.eye(int(dims[1])), format='csc'), sps.eye(int(dims[0])), format='csc')
            + sps.kron(sps.kron(sps.eye(int(dims[2])), Dyy, format='csc'), sps.eye(int(dims[0])), format='csc')
            + sps.kron(sps.kron(sps.eye(int(dims[2])), sps.eye(int(dims[1])), format='csc'), Dxx, format='csc')
        )

    else:
        # Complain and bomb out
        raise ValueError('incorrect number of spatial dimensions.')

    return L


def _grumble(
    dims: np.ndarray,
    extents: np.ndarray,
    nstenc: int,
) -> None:
    """Input validation for fdlap."""

    dims = np.asarray(dims).ravel()
    extents = np.asarray(extents).ravel()

    if (
        not np.issubdtype(dims.dtype, np.number)
        or not np.all(np.isreal(dims))
        or np.any(dims < 1)
        or np.any(dims != np.round(dims))
    ):
        raise ValueError('npoints must be a three-element vector of positive integers.')

    if not np.issubdtype(extents.dtype, np.number) or not np.all(np.isreal(extents)) or np.any(extents <= 0):
        raise ValueError('extents must be an array of positive real numbers.')

    if np.any(dims < nstenc):
        raise ValueError('array dimension is not big enough for the finite difference stencil specified.')

    if nstenc != int(nstenc) or nstenc % 2 != 1 or nstenc < 3:
        raise ValueError('the number of stencil points must be an odd integer greater or equal to 3.')


# We owe no morality to those who hold us under a gun.
#
# Ayn Rand
