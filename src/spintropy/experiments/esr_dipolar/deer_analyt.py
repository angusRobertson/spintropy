"""
Analytical expression for a DEER trace for two spins in the
presence of dipolar and exchange coupling.

Syntax:

    deer = deer_analyt(D, J, t)

Parameters:

    D - dipolar coupling, angular frequency units, the
        coefficient in front of (1-3*cos(theta)^2)*Lz*Sz
        in the spin Hamiltonian

    J - exchange coupling, angular frequency units, NMR
        convention (no factor of 2 in front), the coef-
        ficient in front of L*S in the spin Hamiltonian

    t - array of time points, seconds

Output:

    deer - an array of DEER form factor values of the same
           dimension as t

Translated from deer_analyt.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_analyt.m

"""

from __future__ import annotations

import numpy as np
from scipy.special import fresnel
from spintropy import add_citation


@add_citation('Richert2017', 'Analytical DEER trace formula')
def deer_analyt(
    D: int | float | np.integer | np.floating,
    J: int | float | np.integer | np.floating,
    t: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Analytical DEER trace using Kuprov's formula
    (http://dx.doi.org/10.1038/ncomms14842).
    """

    # Check consistency
    _grumble(D, J, t)

    # A single time point is a zero-dimensional array
    t = np.asarray(t)

    # Fresnel integrals: scipy.special.fresnel returns (S, C)
    arg = np.sqrt(6.0 * D * t / np.pi)
    S_vals, C_vals = fresnel(arg)

    # Use Kuprov's formula
    deer = np.asarray(np.sqrt(np.pi / (6.0 * D * t)) * (np.cos((D + J) * t) * C_vals + np.sin((D + J) * t) * S_vals))

    # Remove zero time indeterminacy
    deer[t == 0] = 1.0

    return deer


def _grumble(
    D: int | float | np.integer | np.floating,
    J: int | float | np.integer | np.floating,
    t: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement."""
    if (
        not np.issubdtype(np.asarray(D).dtype, np.number)
        or not np.isrealobj(D)
        or not (np.size(D) == 1)
        or not (np.asarray(D) > 0)
    ):
        raise ValueError('D must be a positive real number.')
    if not np.issubdtype(np.asarray(J).dtype, np.number) or not np.isrealobj(J) or not (np.size(J) == 1):
        raise ValueError('J must be a real number.')
    if (
        not np.issubdtype(np.asarray(t).dtype, np.number)
        or not np.isrealobj(t)
        or np.any(np.logical_not(np.ravel(t) >= 0))
    ):
        raise ValueError('t must be an array of non-negative real numbers.')
