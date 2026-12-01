"""
Returns the finite-difference Hessian of a 3D array using a finite
difference scheme with a user-specified number of stencil points and
a unit grid spacing. The dimensions of the 3D array are assumed to
be ordered as [X Y Z]. Syntax:

    H = fdhess(A, nstenc)

Parameters:

    A      - a 3D array with dimensions ordered as [X Y Z]

    nstenc - number of points in the finite difference stencil,
             periodic boundary conditions are used

Outputs:

    H      - a 3x3 list of lists of 3D arrays ordered as:

             [[d2A_dxdx, d2A_dxdy, d2A_dxdz],
              [d2A_dydx, d2A_dydy, d2A_dydz],
              [d2A_dzdx, d2A_dzdy, d2A_dzdz]]

Translated from fdhess.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdhess.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fdmat


def fdhess(A: np.ndarray, nstenc: int) -> list[list[np.ndarray]]:
    """Computes the finite-difference Hessian of a 3D array.

    Parameters
    ----------
    A : ndarray
        3D array with dimensions ordered as [X, Y, Z].
    nstenc : int
        Number of stencil points (odd integer >= 3).

    Returns
    -------
    H : list of lists
        3x3 list of lists of 3D arrays representing the Hessian.
    """

    # Check consistency
    _grumble(A, nstenc)

    # Get dimensions
    nx, ny, nz = A.shape

    # Build finite difference matrices for each dimension and derivative order
    fd_x1 = fdmat(nx, nstenc, 1)
    fd_x2 = fdmat(nx, nstenc, 2)
    fd_y1 = fdmat(ny, nstenc, 1)
    fd_y2 = fdmat(ny, nstenc, 2)
    fd_z1 = fdmat(nz, nstenc, 1)
    fd_z2 = fdmat(nz, nstenc, 2)

    # Identity matrices
    Ix = sps.eye(nx, format='csc')
    Iy = sps.eye(ny, format='csc')
    Iz = sps.eye(nz, format='csc')

    # Vectorise A in column-major order
    a_vec = A.ravel(order='F')

    # Compute second derivatives using Kronecker products, the factors running
    # z, y, x because the column-major vec(A) runs fastest along x
    d2A_dzdz = (sps.kron(sps.kron(fd_z2, Iy), Ix) @ a_vec).reshape(A.shape, order='F')
    d2A_dzdy = (sps.kron(sps.kron(fd_z1, fd_y1), Ix) @ a_vec).reshape(A.shape, order='F')
    d2A_dzdx = (sps.kron(sps.kron(fd_z1, Iy), fd_x1) @ a_vec).reshape(A.shape, order='F')
    d2A_dydz = (sps.kron(sps.kron(fd_z1, fd_y1), Ix) @ a_vec).reshape(A.shape, order='F')
    d2A_dydy = (sps.kron(sps.kron(Iz, fd_y2), Ix) @ a_vec).reshape(A.shape, order='F')
    d2A_dydx = (sps.kron(sps.kron(Iz, fd_y1), fd_x1) @ a_vec).reshape(A.shape, order='F')
    d2A_dxdz = (sps.kron(sps.kron(fd_z1, Iy), fd_x1) @ a_vec).reshape(A.shape, order='F')
    d2A_dxdy = (sps.kron(sps.kron(Iz, fd_y1), fd_x1) @ a_vec).reshape(A.shape, order='F')
    d2A_dxdx = (sps.kron(sps.kron(Iz, Iy), fd_x2) @ a_vec).reshape(A.shape, order='F')

    # Form the Hessian array
    H = [[d2A_dxdx, d2A_dxdy, d2A_dxdz], [d2A_dydx, d2A_dydy, d2A_dydz], [d2A_dzdx, d2A_dzdy, d2A_dzdz]]

    return H


def _grumble(A: np.ndarray, nstenc: int) -> None:
    """Consistency enforcement for fdhess inputs."""
    if not isinstance(A, np.ndarray) or A.ndim != 3:
        raise ValueError('A must be a three-dimensional numeric array.')
    if any(s < nstenc for s in A.shape):
        raise ValueError('the dimension of A is not big enough for the finite difference stencil specified.')
