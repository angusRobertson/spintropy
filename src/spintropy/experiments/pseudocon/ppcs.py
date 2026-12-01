"""
Computes pseudocontact shift from a point electron centre at the
nuclear coordinates supplied. Syntax:

    pcs = ppcs(nxyz, sxyz, chi)

Parameters:

    chi     - magnetic susceptibility tensor in cubic Angstroms
              as a 3x3 matrix, or its five unique components
              ordered as

               [chi[0,0] chi[0,1] chi[0,2] chi[1,1] chi[1,2]]

    nxyz    - nuclear coordinates as [x, y, z] with multiple rows,
              at which PCS is to be evaluated, in Angstroms.

    sxyz    - susceptibility centre coordinates as [x, y, z], in
              Angstroms.

Output:

    pcs     - predicted pseudocontact shift (in ppm) at each of
              the nuclei.

Translated from ppcs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ppcs.m

"""

from __future__ import annotations

import numpy as np

from spintropy import qform2sph, xyz2sph, spher_harmon


def ppcs(nxyz: np.ndarray, sxyz: np.ndarray, chi: np.ndarray) -> np.ndarray:
    """Computes PCS from a point electron model.

    Parameters
    ----------
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    sxyz : np.ndarray
        Susceptibility centre coordinates as 1x3 array.
    chi : np.ndarray
        3x3 susceptibility tensor or 5-element vector of unique components.

    Returns
    -------
    pcs : np.ndarray
        Predicted PCS in ppm at each nucleus.
    """

    # Form susceptibility tensor from 5 unique elements if needed
    chi = np.asarray(chi, dtype=float)
    if chi.size == 5:
        chi = chi.ravel()
        chi = np.array([[chi[0], chi[1], chi[2]], [chi[1], chi[3], chi[4]], [chi[2], chi[4], -chi[0] - chi[3]]])

    # Check consistency
    _grumble(nxyz, sxyz, chi)

    # Put the metal at the origin
    nxyz = nxyz - np.tile(sxyz.ravel(), (nxyz.shape[0], 1))

    # Convert coordinates to spherical
    r, theta, phi = xyz2sph(nxyz[:, 0], nxyz[:, 1], nxyz[:, 2])

    # Get the irreducible components
    _, _, chi2 = qform2sph(chi)

    # Preallocate the answer
    pcs = np.zeros(r.shape, dtype=complex)

    # Sum the spherical harmonic expansion
    for m in [2, 1, 0, -1, -2]:
        pcs = pcs + (1.0 / (4 * np.pi)) * chi2[-m + 2] * (r ** (-3)) * spher_harmon(2, m, theta, phi)

    # Convert to ppm and clean up
    pcs = 1e6 * np.real(pcs)

    return pcs


def _grumble(nxyz: np.ndarray, sxyz: np.ndarray, chi: np.ndarray) -> None:
    """Consistency enforcement for ppcs."""
    if (not np.isrealobj(nxyz)) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz must be a real matrix with three columns.')
    sxyz = np.asarray(sxyz).ravel()
    if (not np.isrealobj(sxyz)) or (sxyz.size != 3):
        raise ValueError('sxyz must be a real row vector with three elements.')
    if (not np.isrealobj(chi)) or (chi.shape != (3, 3)):
        raise ValueError('chi must be a real 3x3 matrix or a vector of five real numbers.')
