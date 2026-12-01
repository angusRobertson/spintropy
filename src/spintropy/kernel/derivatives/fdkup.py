"""
Returns a finite difference representation of the Kuprov operator:

    K[rho] = -(1/3) * Trace(Hessian[rho] * chi)

with the number of stencil points in the finite difference approximation
specified by user. The resulting operator is a sparse matrix designed to
act on the vectorisation of rho. The dimensions of rho are assumed to be
ordered as [X Y Z]. For further information, see
http://dx.doi.org/10.1039/C4CP03106G. Syntax:

    K = fdkup(npoints, extents, chi, nstenc)

Parameters:

    npoints -  a three-element array specifying the dimensions
               of the 3D cube of data that the operator will be
               acting on, in Angstroms. The dimensions are assumed
               to be ordered as [X Y Z].

    chi     -  the electron magnetic susceptibility tensor in
               cubic Angstroms, a symmetric 3x3 matrix.

    extents -  a three-element array specifying axis extents
               in Angstroms. The dimensions are assumed to be
               ordered as [X Y Z].

    nstenc  -  number of finite-difference stencil points for
               the finite-difference approximation. Periodic
               boundary conditions are used.

Outputs:

    K       -  a sparse matrix designed to act on the vectorization
               of the array. The dimensions are assumed to be ordered
               as [X Y Z].

Translated from fdkup.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdkup.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, fdmat


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def fdkup(
    npoints: np.ndarray,
    extents: np.ndarray,
    chi: np.ndarray,
    nstenc: int,
) -> sps.spmatrix:
    """Builds the finite-difference Kuprov operator.

    Parameters
    ----------
    npoints : array_like
        Three-element array of grid dimensions [nx, ny, nz].
    extents : array_like
        Three-element array of axis extents in Angstroms.
    chi : ndarray
        3x3 symmetric electron magnetic susceptibility tensor.
    nstenc : int
        Number of finite-difference stencil points (odd, >= 3).

    Returns
    -------
    K : sparse matrix (CSC)
        The Kuprov operator acting on the vectorised 3D array.
    """

    # Check consistency
    _grumble(npoints, extents, chi, nstenc)

    # Ensure arrays
    npoints = np.asarray(npoints, dtype=int)
    extents = np.asarray(extents, dtype=float)
    chi = np.asarray(chi, dtype=float)

    # Extract dimensions
    nx, ny, nz = npoints

    # Identity matrices
    Ix = sps.eye(nx, format='csc')
    Iy = sps.eye(ny, format='csc')
    Iz = sps.eye(nz, format='csc')

    # Build finite difference matrices
    fd_x1 = fdmat(nx, nstenc, 1)
    fd_x2 = fdmat(nx, nstenc, 2)
    fd_y1 = fdmat(ny, nstenc, 1)
    fd_y2 = fdmat(ny, nstenc, 2)
    fd_z1 = fdmat(nz, nstenc, 1)
    fd_z2 = fdmat(nz, nstenc, 2)

    # Build second derivative operators
    d2_dzdz = sps.kron(sps.kron(fd_z2, Iy), Ix)
    d2_dydy = sps.kron(sps.kron(Iz, fd_y2), Ix)
    d2_dxdx = sps.kron(sps.kron(Iz, Iy), fd_x2)
    d2_dydx = sps.kron(sps.kron(Iz, fd_y1), fd_x1)
    d2_dzdx = sps.kron(sps.kron(fd_z1, Iy), fd_x1)
    d2_dzdy = sps.kron(sps.kron(fd_z1, fd_y1), Ix)

    # Symmetry: mixed partials are equal
    d2_dxdz = d2_dzdx
    d2_dydz = d2_dzdy
    d2_dxdy = d2_dydx

    # Normalise second derivative operators by grid spacing
    sx = float(nx) / extents[0]
    sy = float(ny) / extents[1]
    sz = float(nz) / extents[2]

    d2_dxdx = (sx * sx) * d2_dxdx
    d2_dxdy = (sx * sy) * d2_dxdy
    d2_dxdz = (sx * sz) * d2_dxdz
    d2_dydx = (sy * sx) * d2_dydx
    d2_dydy = (sy * sy) * d2_dydy
    d2_dydz = (sy * sz) * d2_dydz
    d2_dzdx = (sz * sx) * d2_dzdx
    d2_dzdy = (sz * sy) * d2_dzdy
    d2_dzdz = (sz * sz) * d2_dzdz

    # Form the Kuprov operator
    K = -(1.0 / 3.0) * (
        chi[0, 0] * d2_dxdx
        + chi[0, 1] * d2_dxdy
        + chi[0, 2] * d2_dxdz
        + chi[1, 0] * d2_dydx
        + chi[1, 1] * d2_dydy
        + chi[1, 2] * d2_dydz
        + chi[2, 0] * d2_dzdx
        + chi[2, 1] * d2_dzdy
        + chi[2, 2] * d2_dzdz
    )

    return K


def _grumble(
    npoints: np.ndarray,
    extents: np.ndarray,
    chi: np.ndarray,
    nstenc: int,
) -> None:
    """Consistency enforcement for fdkup inputs."""
    npoints = np.asarray(npoints)
    if not np.isrealobj(npoints) or npoints.size != 3 or np.any(npoints < 1) or np.any(npoints != npoints.astype(int)):
        raise ValueError('dims must be a three-element vector of positive integers.')
    extents = np.asarray(extents)
    if not np.isrealobj(extents) or extents.size != 3 or np.any(extents <= 0):
        raise ValueError('extents must be a three-element vector of positive real numbers.')
    if np.any(npoints < nstenc):
        raise ValueError('array dimension is not big enough for the finite difference stencil specified.')
    if nstenc != int(nstenc) or nstenc % 2 != 1 or nstenc < 3:
        raise ValueError('the number of stencil points must be an odd integer greater than or equal to 3.')
    chi = np.asarray(chi)
    if not np.isrealobj(chi) or chi.shape != (3, 3) or np.linalg.norm(chi - chi.T, 1) > 1e-10:
        raise ValueError('chi must be a real symmetric 3x3 matrix.')
