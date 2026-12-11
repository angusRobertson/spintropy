"""
Returns a Fourier spectral representation of the Laplacian acting
on a 3D data array.

Syntax:

    L = fourlap(npoints, extents)

Parameters:

    npoints -  a three-element vector specifying the number of
               discretization points in each dimension of the
               3D cube of data that the operator will be acting
               on, ordered as [X Y Z].

    extents -  a three-element vector specifying axis extents,
               ordered as [X Y Z].

Outputs:

    L - Fourier spectral Laplacian, a sparse matrix designed to act
        on the vectorization of the 3D data array. The dimensions of
        the data array are assumed to be ordered as [X Y Z].

Note: periodic boundary conditions.

Translated from fourlap.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fourlap.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fourdif


def fourlap(
    npoints: np.ndarray,
    extents: np.ndarray,
) -> sps.spmatrix | np.ndarray:
    """Returns a Fourier spectral Laplacian operator.

    The Laplacian of a one-dimensional grid is the full second
    derivative matrix; two- and three-dimensional ones are sparse.
    """

    # Check consistency
    _grumble(npoints, extents)

    # Ensure numpy arrays
    npoints = np.asarray(npoints).ravel()
    extents = np.asarray(extents).ravel()

    ndims = len(npoints)

    # Request explicit Fourier differentiation
    spin_system: dict = {'sys': {'enable': []}}

    if ndims == 1:
        # Get differentiation matrices
        _, Dxx = fourdif(spin_system, int(npoints[0]), 2)

        # Normalize differentiation matrices
        Dxx = (2 * np.pi / extents[0]) ** 2 * Dxx

        # Compute the Laplacian
        L = Dxx

    elif ndims == 2:
        # Get differentiation matrices
        _, Dxx = fourdif(spin_system, int(npoints[0]), 2)
        _, Dyy = fourdif(spin_system, int(npoints[1]), 2)

        # Normalize differentiation matrices
        Dxx = (2 * np.pi / extents[0]) ** 2 * Dxx
        Dyy = (2 * np.pi / extents[1]) ** 2 * Dyy

        # Compute the Laplacian
        L = sps.kron(sps.csc_matrix(Dyy), sps.eye(int(npoints[0])), format='csc') + sps.kron(
            sps.eye(int(npoints[1])), sps.csc_matrix(Dxx), format='csc'
        )

    elif ndims == 3:
        # Get differentiation matrices
        _, Dxx = fourdif(spin_system, int(npoints[0]), 2)
        _, Dyy = fourdif(spin_system, int(npoints[1]), 2)
        _, Dzz = fourdif(spin_system, int(npoints[2]), 2)

        # Normalize differentiation matrices
        Dxx = (2 * np.pi / extents[0]) ** 2 * Dxx
        Dyy = (2 * np.pi / extents[1]) ** 2 * Dyy
        Dzz = (2 * np.pi / extents[2]) ** 2 * Dzz

        # Convert to sparse
        Dxx = sps.csc_matrix(Dxx)
        Dyy = sps.csc_matrix(Dyy)
        Dzz = sps.csc_matrix(Dzz)

        # Compute the Laplacian
        L = (
            sps.kron(sps.kron(Dzz, sps.eye(int(npoints[1])), format='csc'), sps.eye(int(npoints[0])), format='csc')
            + sps.kron(sps.kron(sps.eye(int(npoints[2])), Dyy, format='csc'), sps.eye(int(npoints[0])), format='csc')
            + sps.kron(sps.kron(sps.eye(int(npoints[2])), sps.eye(int(npoints[1])), format='csc'), Dxx, format='csc')
        )

    else:
        # Complain and bomb out
        raise ValueError('incorrect number of spatial dimensions.')

    return L


def _grumble(
    npoints: np.ndarray,
    extents: np.ndarray,
) -> None:
    """Input validation for fourlap."""

    npoints = np.asarray(npoints).ravel()
    extents = np.asarray(extents).ravel()

    if (
        not np.issubdtype(npoints.dtype, np.number)
        or not np.all(np.isreal(npoints))
        or np.any(npoints < 1)
        or np.any(npoints != np.round(npoints))
    ):
        raise ValueError('npoints must be a three-element vector of positive integers.')

    if not np.issubdtype(extents.dtype, np.number) or not np.all(np.isreal(extents)) or np.any(extents <= 0):
        raise ValueError('extents must be an array of positive real numbers.')


# Of course it's the same old story. Truth usually
# is the same old story.
#
# Margaret Thatcher
