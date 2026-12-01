"""
Computes multipole moments from a set of points with user-specified
spin populations. Syntax:

    Ilm = points2mult(xyz, mxyz, rho, ranks, method)

The multipoles in question are described in Equation 32 of:

    http://dx.doi.org/10.1039/C6CP05437D

Parameters:

    xyz    - coordinates as [x, y, z] with multiple rows,
             at which density rho is evaluated, in Angstroms.

    mxyz   - paramagnetic centre coordinates as [x, y, z], in
             Angstroms.

    ranks  - array of ranks of spherical harmonics of the
             probability density

    rho    - column of the densities at the points xyz

    method - 'points' or 'grid'. If the spin density is supplied
             as Mulliken spin populations at individual nuclei,
             choose 'points'; if the spin density is supplied as
             a probability on a uniform cubic grid obtained from
             ndgrid() function and vectorised, use 'grid'.

Output:

    Ilm    - multipole moments of the probability density, a
             list of arrays, one per rank

Translated from points2mult.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=points2mult.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation, xyz2sph, spher_harmon


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def points2mult(
    xyz: np.ndarray, mxyz: np.ndarray, rho: np.ndarray, ranks: np.ndarray | list, method: str
) -> list[np.ndarray]:
    """Computes multipole moments from a set of points.

    Parameters
    ----------
    xyz : np.ndarray
        Coordinates as Nx3 array, in Angstroms.
    mxyz : np.ndarray
        Paramagnetic centre coordinates as 1x3 array, in Angstroms.
    rho : np.ndarray
        Column vector of densities at the points xyz.
    ranks : array_like
        Array of multipole ranks.
    method : str
        'points' or 'grid'.

    Returns
    -------
    Ilm : list of np.ndarray
        Multipole moments of the probability density.
    """

    # Check consistency
    _grumble(xyz, mxyz, rho, ranks)

    # Linear indexing, column by column, takes any shape of ranks
    ranks = np.asarray(ranks, dtype=int).ravel(order='F')
    mxyz = np.asarray(mxyz, dtype=float).ravel()
    rho = np.asarray(rho, dtype=float).ravel()

    # Put the metal at the origin
    xyz = xyz - np.tile(mxyz, (xyz.shape[0], 1))

    # Convert coordinates to spherical
    r, theta, phi = xyz2sph(xyz[:, 0], xyz[:, 1], xyz[:, 2])

    # Compute the coefficients
    Ilm = []
    for i in range(len(ranks)):
        rank = ranks[i]
        coeffs = np.zeros(2 * rank + 1, dtype=complex)
        for m in range(0, rank + 1):
            ylm = spher_harmon(rank, m, theta, phi)
            if m == 0:
                coeffs[rank] = np.sum(rho * r**rank * ylm)
            else:
                val = np.sum(rho * r**rank * ylm)
                coeffs[m + rank] = np.real(val)
                coeffs[-m + rank] = -np.imag(val)
        Ilm.append(np.real(coeffs))

    # Process the options
    if method == 'grid':
        # Compute the volume element
        x_unique = np.unique(xyz[:, 0])
        dx = (np.max(x_unique) - np.min(x_unique)) / (len(x_unique) - 1)
        y_unique = np.unique(xyz[:, 1])
        dy = (np.max(y_unique) - np.min(y_unique)) / (len(y_unique) - 1)
        z_unique = np.unique(xyz[:, 2])
        dz = (np.max(z_unique) - np.min(z_unique)) / (len(z_unique) - 1)

        # Apply the volume element
        Ilm = [coeffs * dx * dy * dz for coeffs in Ilm]

    elif method == 'points':
        # No action necessary
        pass

    else:
        raise ValueError("method must be 'points' or 'grid'.")

    return Ilm


def _grumble(xyz: np.ndarray, mxyz: np.ndarray, rho: np.ndarray, ranks: np.ndarray | list) -> None:
    """Consistency enforcement for points2mult."""
    xyz = np.asarray(xyz)
    if (not np.isrealobj(xyz)) or (xyz.ndim != 2) or (xyz.shape[1] != 3):
        raise ValueError('xyz must be an Nx3 array of atomic coordinates.')
    rho = np.asarray(rho)
    if (not np.isrealobj(rho)) or (rho.ndim > 1 and rho.shape[1] != 1):
        raise ValueError('rho parameter should be a real column vector.')
    if xyz.shape[0] != rho.size:
        raise ValueError('the number of rows in xyz and rho arguments must be the same.')
    mxyz = np.asarray(mxyz).ravel()
    if (not np.isrealobj(mxyz)) or (mxyz.size != 3):
        raise ValueError('mxyz parameter should be a real row vector with three elements.')
    ranks = np.asarray(ranks)
    if not np.isrealobj(ranks):
        raise ValueError('ranks must be a real vector.')

    # Refuse a fractional rank before it reaches the spherical harmonics
    if np.any(np.mod(ranks, 1) != 0):
        raise ValueError('l must be a non-negative real integer.')
