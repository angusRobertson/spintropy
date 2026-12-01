"""
Converts the Weblab one-cone model parameters into NQI
tensors used by Spinach.

Syntax:

    Q_list = weblab2nqi(C_q, eta_q, I, alpha, theta, phi)
    Q_list = weblab2nqi(C_q, eta_q, I, alpha, theta, phi, 3)
    Q_list = weblab2nqi(C_q, eta_q, I, alpha, theta, n_sites=4)
    Q_list = weblab2nqi(C_q, eta_q, I, alpha, theta, n_sites=6)

Parameters:

    C_q          - quadrupolar coupling constant e^2*q*Q/h
                   in Hz

    eta_q        - quadrupolar tensor asymmetry parameter

    I            - spin quantum number

    alpha
    theta
    phi          - the three angles of Weblab cone model,
                   in radians; the four- and six-site modes
                   place the sites on fixed azimuth grids,
                   [0 1 2 3]*pi/2 and [0 1 2 3 4 5]*pi/3
                   respectively, and must therefore be
                   called without phi

    n_sites      - (optional) number of sites: 2, 3, 4, or 6
                   default is 2

Outputs:

    Q_list       - list of quadrupolar coupling tensors as
                   3x3 matrices in Hz

Translated from weblab2nqi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=weblab2nqi.m

"""

from __future__ import annotations

import numpy as np

from spintropy import eeqq2nqi, isnumeric


def weblab2nqi(
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    I: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
    theta: int | float | np.integer | np.floating,
    phi: int | float | np.integer | np.floating | None = None,
    n_sites: int = 2,
) -> list[np.ndarray]:
    """Converts Weblab one-cone model parameters into NQI tensors.

    Parameters
    ----------
    C_q : float
        Quadrupolar coupling constant e^2*q*Q/h in Hz.
    eta_q : float
        Quadrupolar tensor asymmetry parameter.
    I : float
        Spin quantum number.
    alpha : float
        First angle of Weblab cone model, in radians.
    theta : float
        Second angle of Weblab cone model, in radians.
    phi : float, optional
        Third angle of Weblab cone model, in radians. Required
        for n_sites 2 and 3, and rejected for n_sites 4 and 6,
        which place their sites on a fixed azimuth grid.
    n_sites : int, optional
        Number of sites: 2, 3, 4, or 6. Default is 2.

    Returns
    -------
    Q_list : list of np.ndarray
        List of n_sites quadrupolar coupling tensors as 3x3
        matrices in Hz.
    """

    # Check consistency
    _grumble(C_q, eta_q, I, alpha, theta, phi, n_sites)

    # Translate conventions and call eeqq2nqi
    # DIV: c6f82dcc9d475f7c05b5cd
    if n_sites == 2:
        # Two sites
        Q_list = [
            eeqq2nqi(C_q, eta_q, I, np.array([-phi / 2, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([+phi / 2, theta, alpha])),
        ]

    elif n_sites == 3:
        # Three sites
        Q_list = [
            eeqq2nqi(C_q, eta_q, I, np.array([-phi, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([0, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([+phi, theta, alpha])),
        ]

    elif n_sites == 4:
        # Four sites, fixed azimuth grid
        Q_list = [
            eeqq2nqi(C_q, eta_q, I, np.array([0 * np.pi / 2, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([1 * np.pi / 2, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([2 * np.pi / 2, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([3 * np.pi / 2, theta, alpha])),
        ]

    elif n_sites == 6:
        # Six sites, fixed azimuth grid
        Q_list = [
            eeqq2nqi(C_q, eta_q, I, np.array([0 * np.pi / 3, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([1 * np.pi / 3, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([2 * np.pi / 3, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([3 * np.pi / 3, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([4 * np.pi / 3, theta, alpha])),
            eeqq2nqi(C_q, eta_q, I, np.array([5 * np.pi / 3, theta, alpha])),
        ]

    else:
        # Complain and bomb out
        raise ValueError('n_sites must be 2, 3, 4, or 6.')

    return Q_list


def _grumble(
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    I: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
    theta: int | float | np.integer | np.floating,
    phi: int | float | np.integer | np.floating | None,
    n_sites: int,
) -> None:
    """Input validation for weblab2nqi."""

    # Two- and three-site modes need phi, four- and six-site modes refuse it
    if n_sites in (2, 3) and phi is None:
        raise ValueError('phi is required in the two- and three-output modes.')
    if n_sites in (4, 6) and phi is not None:
        raise ValueError('phi is not accepted in the four- and six-output modes.')

    # Only the angles that were supplied are checked
    supplied = [('C_q', C_q), ('eta_q', eta_q), ('I', I), ('alpha', alpha), ('theta', theta)]
    if phi is not None:
        supplied.append(('phi', phi))

    # All inputs must be numeric
    for name, val in supplied:
        if not isinstance(val, (int, float, np.integer, np.floating)) or not isnumeric(val):
            raise ValueError('all inputs must be numeric.')

    # All inputs must be real
    for name, val in supplied:
        if np.iscomplex(val):
            raise ValueError('all inputs must be real.')

    # All inputs must be scalar
    for name, val in supplied:
        if not np.isscalar(val):
            raise ValueError('all inputs must be scalar.')

    # n_sites must be an integer
    if not isinstance(n_sites, (int, np.integer)):
        raise ValueError('n_sites must be 2, 3, 4, or 6.')

    # I must be integer or half-integer >= 1
    if not np.isscalar(I) or I < 1 or (2 * I + 1) % 1 != 0:
        raise ValueError('I must be an integer or half-integer greater or equal to 1.')
