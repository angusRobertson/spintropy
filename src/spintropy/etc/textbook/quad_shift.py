"""
Second order shift of the centre of gravity of the powder pattern
of |S,m> to |S,m-1> transition in the NMR spectrum of a quadrupo-
lar nucleus with spin S. Equation (3) from

    https://doi.org/10.1016/0009-2614(85)85414-2

Syntax:

    delta = quad_shift(Cq, eta, v0, S, m)

Parameters:

    Cq    - quadrupolar constant, Hz

    eta   - quadrupolar asymmetry parameter

    v0    - Larmor frequency of the nucleus, Hz

    S     - spin quantum number of the nucleus

    m     - projection quantum number of the
            starting energy level

Outputs:

    delta - quadrupolar shift in ppm

Note: a few papers contain an incorrect version of this expressi-
      on; the one used here was tested against pure numerics and
      found to be correct.

Translated from quad_shift.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=quad_shift.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Samoson1985', 'Satellite transition quadrupolar powder NMR')
def quad_shift(
    Cq: int | float | np.integer | np.floating,
    eta: int | float | np.integer | np.floating,
    v0: int | float | np.integer | np.floating,
    S: int | float | np.integer | np.floating,
    m: int | float | np.integer | np.floating,
) -> float:
    """
    Second order quadrupolar shift of the centre of gravity of the
    powder pattern of |S,m> to |S,m-1> transition.

    Parameters
    ----------
    Cq : float
        Quadrupolar constant in Hz.

    eta : float
        Quadrupolar asymmetry parameter.

    v0 : float
        Larmor frequency of the nucleus in Hz.

    S : float
        Spin quantum number of the nucleus.

    m : float
        Projection quantum number of the starting energy level.

    Returns
    -------
    delta : float
        Quadrupolar shift in ppm.
    """

    # Check consistency
    _grumble(Cq, eta, v0, S, m)

    # Use Samoson's expression
    delta = (
        -1e6
        * (3.0 / 40.0)
        * (Cq / v0) ** 2
        * (1 + eta**2 / 3)
        * (S * (S + 1) - 9 * m * (m - 1) - 3)
        / (S**2 * (2 * S - 1) ** 2)
    )

    return delta


def _grumble(
    Cq: int | float | np.integer | np.floating,
    eta: int | float | np.integer | np.floating,
    v0: int | float | np.integer | np.floating,
    S: int | float | np.integer | np.floating,
    m: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for quad_shift inputs."""
    if not isinstance(Cq, (int, float, np.integer, np.floating)):
        raise ValueError('Cq must be a real scalar.')
    if np.iscomplex(Cq):
        raise ValueError('Cq must be a real scalar.')
    if not isinstance(eta, (int, float, np.integer, np.floating)):
        raise ValueError('eta must be a real scalar.')
    if np.iscomplex(eta):
        raise ValueError('eta must be a real scalar.')
    if not isinstance(v0, (int, float, np.integer, np.floating)):
        raise ValueError('v0 must be a real scalar.')
    if np.iscomplex(v0):
        raise ValueError('v0 must be a real scalar.')
    if not isinstance(S, (int, float, np.integer, np.floating)):
        raise ValueError('S must be integer or half-integer, and greater than 1/2.')
    if np.iscomplex(S):
        raise ValueError('S must be integer or half-integer, and greater than 1/2.')
    if S < 1 or (S % 1 != 0 and (2 * S) % 1 != 0):
        raise ValueError('S must be integer or half-integer, and greater than 1/2.')
    if not isinstance(m, (int, float, np.integer, np.floating)):
        raise ValueError('m must indicate an existing |S,m> to |S,m-1> transition.')
    if np.iscomplex(m):
        raise ValueError('m must indicate an existing |S,m> to |S,m-1> transition.')
    if m > S or m < (1 - S) or (m % 1 != 0 and (2 * m) % 1 != 0):
        raise ValueError('m must indicate an existing |S,m> to |S,m-1> transition.')


# Two computer games have influenced IK in a profound
# way: "Baldur's Gate 2" (by the story of Jon Irenicus)
# and "Planescape: Torment" (by many things, but most
# of all by the story of Deionarra). Do not start these
# games unless you have a month to spare.
