"""
The r1n_dnp nuclear relaxation rate, adapted to the orientation-dependent
rate protocol that inter['r1_rates'] expects, and picklable.

The examples in this directory bind the first six arguments with
functools.partial and hand the result to inter['r1_rates']:

    inter['r1_rates'] = [1e3, partial(r1n_dnp_rate, sys['magnet'],
                                      inter['temperature'], 2.00230,
                                      1e-3, 52, r_en)]

which leaves a callable of the three Euler angles -- the shape
rlx_t1_t2 calls it with.

Syntax:

    R1n = r1n_dnp_rate(B0, T, g, T1e, T1n_bulk, r, alp, bet, gam)

Parameters:

    B0       - main magnet field, Tesla

    T        - absolute temperature, Kelvin

    g        - electron g-factor, Bohr
               magneton units

    T1e      - electron longitudinal rela-
               xation time, seconds

    T1n_bulk - nuclear longitudinal relaxa-
               tion time far away from the
               electron

    r        - electron-nuclear distance,
               Angstrom

    alp,bet, - Euler angles of the current
    gam        powder grid orientation, ra-
               dians. Only bet is used: the
               rate depends on the angle
               between the field and the
               electron-nuclear vector

Outputs:

    R1n      - nuclear relaxation rate, Hz

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy.etc.textbook.r1n_dnp import r1n_dnp


def r1n_dnp_rate(
    B0: float,
    T: float,
    g: float,
    T1e: float,
    T1n_bulk: float,
    r: float,
    alp: float,
    bet: float,
    gam: float,
) -> float:
    """
    r1n_dnp under the three-angle rate protocol.

    Parameters
    ----------
    B0 : float
        Main magnet field in Tesla.

    T : float
        Absolute temperature in Kelvin.

    g : float
        Electron g-factor in Bohr magneton units.

    T1e : float
        Electron longitudinal relaxation time in seconds.

    T1n_bulk : float
        Nuclear longitudinal relaxation time far away
        from the electron, in seconds.

    r : float
        Electron-nuclear distance in Angstrom.

    alp, bet, gam : float
        Euler angles of the current powder grid orientation,
        in radians. The rate depends on bet alone.

    Returns
    -------
    R1n : float
        Nuclear relaxation rate in Hz.
    """

    # Angle between the field and the electron-nuclear vector
    return r1n_dnp(B0, T, g, T1e, T1n_bulk, r, bet)
