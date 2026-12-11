"""
Converts point electron and nuclear coordinates into a hyper-
fine interaction tensor. Syntax:

    A = xyz2hfc(exyz, nxyz, isotope)

Parameters:

    exyz     - Cartesian coordinates of the electron,
               a 1x3 row vector in Angstrom

    nxyz     - Cartesian coordinates of the nucleus,
               a 1x3 row vector in Angstrom

    isotope  - isotope specification, e.g. '13C'

Outputs:

    A        - hyperfine coupling tensor, Gauss

Note: Gauss units are used for hyperfine couplings because
      they do not depend on the electron g-tensor.

Note: the tensor returned is the one that enters the spin
      Hamiltonian as S*A*I; it does not scale with the num-
      ber of unpaired electrons because the electron spin
      operator already carries that magnitude.

Translated from xyz2hfc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xyz2hfc.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin


def xyz2hfc(
    exyz: np.ndarray,
    nxyz: np.ndarray,
    isotope: str,
) -> np.ndarray:
    """
    Convert electron and nuclear coordinates to a hyperfine
    coupling tensor.

    Parameters
    ----------
    exyz : array_like
        Electron coordinates in Angstrom, a 1x3 real row vector:
        shape (1, 3).

    nxyz : array_like
        Nuclear coordinates in Angstrom, a 1x3 real row vector:
        shape (1, 3).

    isotope : str
        Isotope specification string, e.g. '13C'.

    Returns
    -------
    A : numpy.ndarray
        3x3 hyperfine coupling tensor in Gauss.
    """

    # Check consistency
    _grumble(exyz, nxyz, isotope)

    # Convert to numpy arrays
    exyz = np.asarray(exyz, dtype=float).ravel()
    nxyz = np.asarray(nxyz, dtype=float).ravel()

    # Fundamental constants
    hbar = 1.054571730e-34
    mu0 = 4.0 * np.pi * 1e-7

    # Get magnetogyric ratios
    _, gamma_n, _ = spin(isotope)

    # Set the origin
    nxyz = nxyz - exyz

    # Collect fundamental constants
    C = 1e4 * gamma_n * hbar * mu0 / (4.0 * np.pi * (1e-10) ** 3)

    # Compute the dipolar matrix
    r = np.linalg.norm(nxyz)
    D = 3.0 * np.outer(nxyz, nxyz) / r**5 - np.eye(3) / r**3

    # Compute the dipolar coupling matrix
    A = C * D

    return A


def _grumble(
    exyz: np.ndarray,
    nxyz: np.ndarray,
    isotope: str,
) -> None:
    """Consistency enforcement for xyz2hfc inputs."""
    exyz = np.asarray(exyz)
    nxyz = np.asarray(nxyz)
    if not np.isrealobj(exyz) or exyz.shape != (1, 3):
        raise ValueError('exyz must be a 1x3 real row vector.')
    if not np.isrealobj(nxyz) or nxyz.shape != (1, 3):
        raise ValueError('nxyz must be a 1x3 real row vector.')
    if np.linalg.norm(np.ravel(nxyz) - np.ravel(exyz)) == 0:
        raise ValueError('e_xyz and n_xyz coordinates must be different.')
    if not isinstance(isotope, str):
        raise ValueError('isotope specification must be a character string.')
