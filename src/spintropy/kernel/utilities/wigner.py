"""
Wigner D matrices, defined as (Brink & Satchler, Eq 2.13):

      D = expm(-1j*Lz*alp) @ expm(-1j*Ly*bet) @ expm(-1j*Lz*gam)

where Lx, Ly, Lz are Pauli matrices. Syntax:

                     D = wigner(l, alp, bet, gam)

Parameters:

      l    - rank of the Wigner matrix, may be half-integer

    alp    - alp Euler angle, radians

    bet    - bet Euler angle, radians

    gam    - gam Euler angle, radians

ZYZ convention is used for Euler angles, see Brink and Satchler,
Figures 1 and 2.

Outputs:

      D    - Wigner D matrix with rows and columns sorted
             by descending ranks, for example (l=2):

                     [D( 2,2)  ...  D( 2,-2)
                        ...    ...    ...
                      D(-2,2)  ...  D(-2,-2)]

The output is to be used as y = D @ x, where x is a column vector
of irreducible spherical tensor coefficients, listed vertically in
the order: T(2,2), T(2,1), T(2,0), T(2,-1), T(2,-2).

Translated from wigner.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wigner.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from spintropy import pauli


def wigner(
    l: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> np.ndarray:
    """
    Wigner D matrix for given rank and Euler angles.

    Parameters
    ----------
    l : int or float
        Rank of the Wigner matrix (non-negative integer or
        half-integer).

    alp : float
        First Euler angle (alpha), radians.

    bet : float
        Second Euler angle (beta), radians.

    gam : float
        Third Euler angle (gamma), radians.

    Returns
    -------
    d : numpy.ndarray
        Wigner D matrix of shape (2*l+1, 2*l+1), complex.
    """

    # Check consistency
    _grumble(l, alp, bet, gam)

    # Rank 1 hard-coded for speed
    if l == 1:
        # Blob components
        egp1 = np.exp(-1j * 1 * gam)
        egm1 = np.exp(-1j * (-1) * gam)
        eap1 = np.exp(-1j * 1 * alp)
        eam1 = np.exp(-1j * (-1) * alp)
        sb = np.sin(bet)
        cb = np.cos(bet)

        # This ugly blob runs faster than the generic expm call below
        d = np.array(
            [
                [eap1 * egp1 * (1 / 2 + cb / 2), -eap1 * sb / np.sqrt(2), eap1 * egm1 * (1 / 2 - cb / 2)],
                [egp1 * sb / np.sqrt(2), cb, -egm1 * sb / np.sqrt(2)],
                [eam1 * egp1 * (1 / 2 - cb / 2), eam1 * sb / np.sqrt(2), eam1 * egm1 * (1 / 2 + cb / 2)],
            ],
            dtype=complex,
        )

    # Rank 2 hard-coded for speed
    elif l == 2:
        # Blob components
        egp2 = np.exp(-1j * 2 * gam)
        egp1 = np.exp(-1j * 1 * gam)
        egm1 = np.exp(-1j * (-1) * gam)
        egm2 = np.exp(-1j * (-2) * gam)
        eap2 = np.exp(-1j * 2 * alp)
        eap1 = np.exp(-1j * 1 * alp)
        eam1 = np.exp(-1j * (-1) * alp)
        eam2 = np.exp(-1j * (-2) * alp)
        sb = np.sin(bet)
        cb = np.cos(bet)
        cbh4 = np.cos(bet / 2) ** 4
        sbh4 = np.sin(bet / 2) ** 4

        # This ugly blob runs faster than the generic expm call below
        d = np.array(
            [
                [
                    eap2 * cbh4 * egp2,
                    eap2 * (-sb * (1 + cb) / 2) * egp1,
                    eap2 * np.sqrt(3 / 8) * sb**2,
                    eap2 * (-sb * (1 - cb) / 2) * egm1,
                    eap2 * sbh4 * egm2,
                ],
                [
                    eap1 * (sb * (cb + 1) / 2) * egp2,
                    eap1 * (2 * cb - 1) * (1 + cb) / 2 * egp1,
                    eap1 * (-np.sqrt(3 / 2) * sb * cb),
                    eap1 * (2 * cb + 1) * (1 - cb) / 2 * egm1,
                    eap1 * (sb * (cb - 1) / 2) * egm2,
                ],
                [
                    np.sqrt(3 / 8) * sb**2 * egp2,
                    np.sqrt(3 / 2) * sb * cb * egp1,
                    (3 * cb**2 - 1) / 2,
                    -np.sqrt(3 / 2) * sb * cb * egm1,
                    np.sqrt(3 / 8) * sb**2 * egm2,
                ],
                [
                    -eam1 * (sb * (cb - 1) / 2) * egp2,
                    eam1 * (2 * cb + 1) * (1 - cb) / 2 * egp1,
                    eam1 * (np.sqrt(3 / 2) * sb * cb),
                    eam1 * (2 * cb - 1) * (1 + cb) / 2 * egm1,
                    eam1 * (-sb * (cb + 1) / 2) * egm2,
                ],
                [
                    eam2 * sbh4 * egp2,
                    eam2 * sb * (1 - cb) / 2 * egp1,
                    eam2 * np.sqrt(3 / 8) * sb**2,
                    eam2 * sb * (1 + cb) / 2 * egm1,
                    eam2 * cbh4 * egm2,
                ],
            ],
            dtype=complex,
        )

    else:
        # Get Pauli matrices
        mult = int(2 * l + 1)
        big_l = pauli(mult)

        # Convert sparse Pauli matrices to dense for expm
        lz = big_l['z'].toarray()
        ly = big_l['y'].toarray()

        # Compute Wigner matrix (Brink & Satchler, Eq 2.13)
        d = sla.expm(-1j * lz * alp) @ sla.expm(-1j * ly * bet) @ sla.expm(-1j * lz * gam)

    return d


def _grumble(
    l: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for wigner inputs."""
    if not isinstance(l, (int, float, np.integer, np.floating)):
        raise ValueError('l must be a non-negative real integer or half-integer.')
    if not np.isreal(l) or not np.isscalar(l):
        raise ValueError('l must be a non-negative real integer or half-integer.')
    if l < 0 or (l % 0.5) != 0:
        raise ValueError('l must be a non-negative real integer or half-integer.')
    if (
        not isinstance(alp, (int, float, np.integer, np.floating))
        or not isinstance(bet, (int, float, np.integer, np.floating))
        or not isinstance(gam, (int, float, np.integer, np.floating))
    ):
        raise ValueError('alp, bet and gam must be real scalars.')
    if not np.isreal(alp) or not np.isreal(bet) or not np.isreal(gam):
        raise ValueError('alp, bet and gam must be real scalars.')
    if not np.isscalar(alp) or not np.isscalar(bet) or not np.isscalar(gam):
        raise ValueError('alp, bet and gam must be real scalars.')
