"""
Converts coordinate specification of the dipolar interaction
into the dipolar interaction constant, three Euler angles,
and the dipolar interaction matrix. Syntax:

    d, alp, bet, gam, M = xyz2dd(r1, r2, isotope1, isotope2)
    d, alp, bet, gam, _ = xyz2dd(r1, r2, isotope1, isotope2,
                                 compute_matrix=False)

Parameters:

    r1, r2       - 3-element arrays of spin coordinates
                   in Angstroms

    isotope1, 2  - isotope specification strings, e.g.
                   '13C'.

Outputs:

    d     - dipolar coupling constant, rad/s

    alp   - alpha Euler angle, radians

    bet   - beta Euler angle, radians

    gam   - gamma Euler angle, radians

    M     - dipolar interaction tensor, rad/s, or None when
            compute_matrix=False

N.B. Euler angles are not uniquely defined for the orientati-
     on of axial interactions (gamma angle can be anything).

N.B. free-particle magnetogyric ratios are used, use xyz2hfc
     if you have electrons in the system.

Translated from xyz2dd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xyz2dd.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin


def xyz2dd(
    r1: np.ndarray,
    r2: np.ndarray,
    isotope1: str,
    isotope2: str,
    compute_matrix: bool = True,
) -> tuple[float, float, float, float, np.ndarray | None]:
    """
    Convert Cartesian coordinates to dipolar interaction parameters.

    Parameters
    ----------
    r1 : array_like
        3-element vector of first spin coordinates in Angstroms.

    r2 : array_like
        3-element vector of second spin coordinates in Angstroms.

    isotope1 : str
        Isotope specification for the first spin, e.g. '13C'.

    isotope2 : str
        Isotope specification for the second spin, e.g. '1H'.

    compute_matrix : bool, optional
        If True, compute the dipolar interaction tensor M. If False,
        M is returned as None and the tensor is never built. Default
        is True.

    Returns
    -------
    d : float
        Dipolar coupling constant in rad/s.

    alp : float
        Alpha Euler angle in radians.

    bet : float
        Beta Euler angle in radians.

    gam : float
        Gamma Euler angle in radians.

    M : numpy.ndarray or None
        3x3 dipolar interaction tensor in rad/s, or None when
        compute_matrix=False. The return arity is always five.
    """

    # Check consistency
    _grumble(r1, r2, isotope1, isotope2)

    # Convert to numpy arrays
    r1 = np.asarray(r1, dtype=float).ravel()
    r2 = np.asarray(r2, dtype=float).ravel()

    # Fundamental constants
    hbar = 1.054571628e-34
    mu0 = 4.0 * np.pi * 1e-7

    # Get the distance
    distance = np.linalg.norm(r2 - r1)

    # Get the unit vector
    ort = (r2 - r1) / distance

    # Get the dipolar interaction constant
    _, gamma1, _ = spin(isotope1)
    _, gamma2, _ = spin(isotope2)
    d = gamma1 * gamma2 * hbar * mu0 / (4.0 * np.pi * (distance * 1e-10) ** 3)

    # Get the Euler angles from the azimuth and the elevation of the unit vector
    azimuth = np.arctan2(ort[1], ort[0])
    elevation = np.arctan2(ort[2], np.sqrt(ort[0] ** 2 + ort[1] ** 2))
    alp = azimuth
    bet = np.pi / 2.0 - elevation
    gam = 0.0

    # Compute the matrix if needed, otherwise leave it declined
    # DIV: 80badf0811124c080ed59e
    M: np.ndarray | None = None
    if compute_matrix:
        # Get the dipolar coupling matrix
        M = d * np.array(
            [
                [1 - 3 * ort[0] * ort[0], -3 * ort[0] * ort[1], -3 * ort[0] * ort[2]],
                [-3 * ort[1] * ort[0], 1 - 3 * ort[1] * ort[1], -3 * ort[1] * ort[2]],
                [-3 * ort[2] * ort[0], -3 * ort[2] * ort[1], 1 - 3 * ort[2] * ort[2]],
            ]
        )

        # Clean up rounding errors
        M = (M + M.T) / 2.0
        M = M - np.eye(3) * np.trace(M) / 3.0

    return d, alp, bet, gam, M


def _grumble(
    r1: np.ndarray,
    r2: np.ndarray,
    isotope1: str,
    isotope2: str,
) -> None:
    """Consistency enforcement for xyz2dd inputs."""
    r1 = np.asarray(r1)
    r2 = np.asarray(r2)
    if not np.isrealobj(r1) or r1.size != 3:
        raise ValueError('r1 must be a three-element real vector.')
    if not np.isrealobj(r2) or r2.size != 3:
        raise ValueError('r2 must be a three-element real vector.')
    if r1.shape != r2.shape:
        raise ValueError('r1 and r2 must have the same dimension.')
    if np.linalg.norm(np.ravel(r2) - np.ravel(r1)) == 0:
        raise ValueError('r1 and r2 coordinates must be different.')
    if not isinstance(isotope1, str) or not isinstance(isotope2, str):
        raise ValueError('isotope specifications must be character strings.')
