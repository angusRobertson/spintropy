"""
A simple model for nuclear longitudinal relaxation rate due to
the presence of an unpaired electron in cryogenic DNP settings.

    [literature reference goes here]

Syntax:

    R1n = r1n_dnp(B0, T, g, T1e, T1n_bulk, r, bet)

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

    bet      - angle between the magnet field
               and the electron-nuclear direc-
               tion, radians

Outputs:

    R1n      - nuclear relaxation rate, Hz

Translated from r1n_dnp.m

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=r1n_dnp.m

"""

from __future__ import annotations

import numpy as np


def r1n_dnp(
    B0: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
    g: int | float | np.integer | np.floating,
    T1e: int | float | np.integer | np.floating,
    T1n_bulk: int | float | np.integer | np.floating,
    r: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
) -> float:
    """
    Nuclear longitudinal relaxation rate due to the presence
    of an unpaired electron in cryogenic DNP settings.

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

    bet : float
        Angle between the magnet field and the
        electron-nuclear direction, in radians.

    Returns
    -------
    R1n : float
        Nuclear relaxation rate in Hz.
    """

    # Check consistency
    _grumble(B0, T, g, T1e, T1n_bulk, r, bet)

    # Fundamental constants: vacuum permeability, Bohr magneton, Boltzmann constant
    mu0 = 4 * np.pi * 1e-7
    muB = 9.274010e-24
    kB = 1.380649e-23

    # Nuclear longitudinal relaxation rate, Hz
    sech_sq = (1.0 / np.cosh(g * muB * B0 / (2 * kB * T))) ** 2
    geom_dd = (1 - 3 * np.cos(bet) ** 2) / (r / 1e10) ** 3
    R1n = ((mu0 / (4 * np.pi)) * (g * muB / B0) * geom_dd) ** 2 * sech_sq / T1e + 1 / T1n_bulk

    return R1n


def _grumble(
    B0: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
    g: int | float | np.integer | np.floating,
    T1e: int | float | np.integer | np.floating,
    T1n_bulk: int | float | np.integer | np.floating,
    r: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for r1n_dnp inputs."""
    if not isinstance(B0, (int, float, np.integer, np.floating)):
        raise ValueError('B0 must be a finite non-zero real number.')
    if not np.isreal(B0) or not np.isfinite(B0) or B0 == 0:
        raise ValueError('B0 must be a finite non-zero real number.')
    if not isinstance(T, (int, float, np.integer, np.floating)):
        raise ValueError('T must be a positive real number.')
    if not np.isreal(T) or T <= 0:
        raise ValueError('T must be a positive real number.')
    if not isinstance(g, (int, float, np.integer, np.floating)):
        raise ValueError('g must be a real number.')
    if not np.isreal(g):
        raise ValueError('g must be a real number.')
    if not isinstance(T1e, (int, float, np.integer, np.floating)):
        raise ValueError('T1e must be a positive real number.')
    if not np.isreal(T1e) or T1e <= 0:
        raise ValueError('T1e must be a positive real number.')
    if not isinstance(T1n_bulk, (int, float, np.integer, np.floating)):
        raise ValueError('T1n_bulk must be a positive real number.')
    if not np.isreal(T1n_bulk) or T1n_bulk <= 0:
        raise ValueError('T1n_bulk must be a positive real number.')
    if not isinstance(r, (int, float, np.integer, np.floating)):
        raise ValueError('r must be a positive real number.')
    if not np.isreal(r) or r <= 0:
        raise ValueError('r must be a positive real number.')
    if not isinstance(bet, (int, float, np.integer, np.floating)):
        raise ValueError('bet must be a real number.')
    if not np.isreal(bet):
        raise ValueError('bet must be a real number.')


# Ludwig Boltzmann, who spent much of his life studying statistical
# mechanics, died in 1906, by his own hand. Paul Ehrenfest, carrying
# on the work, died similarly in 1933. Now it is our turn to study
# statistical mechanics. Perhaps it will be wise to approach the sub-
# ject cautiously.
#
# David Goodstein, "States of Matter"
