"""
Returns the index of the nearest spin to the one specified. Only
spins for which Cartesian coordinates are available are considered.
Syntax:

    k, d = nearest_spin(spin_system, n)

Parameters:

    n   - index of the spin in question (0-based)

Outputs:

    k   - index of the nearest spin (0-based)

    d   - distance to the nearest spin, Angstrom

Translated from nearest_spin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=nearest_spin.m

"""

from __future__ import annotations

import numpy as np


def nearest_spin(spin_system: dict, n: int) -> tuple[int, float]:
    """Returns the index of the nearest spin to the specified one.

    Parameters
    ----------
    spin_system : dict
        Spinach data object with coordinates in
        spin_system['inter']['coordinates'].
    n : int
        Index (0-based) of the spin in question.

    Returns
    -------
    tuple of (int, float)
        (k, d) where k is the index of the nearest spin and
        d is the distance in Angstroms.
    """

    # Check consistency
    _grumble(spin_system, n)

    # Starting point
    k = None
    d = np.inf

    # Get coordinate list
    coords = spin_system['inter']['coordinates']

    # Find the nearest spin
    for s in range(len(coords)):
        if (s != n) and (coords[s] is not None):
            current_dist = np.linalg.norm(np.asarray(coords[s]) - np.asarray(coords[n]), 2)
            if current_dist < d:
                k = s
                d = current_dist

    # Catch pathological cases
    if k is None:
        raise ValueError('no other spin has coordinates')

    return k, d


def _grumble(spin_system: dict, n: int) -> None:
    """Consistency enforcement for nearest_spin inputs."""

    if not (isinstance(n, (int, np.integer)) and n >= 0):
        raise ValueError('n must be a non-negative integer')

    if n >= len(spin_system['comp']['isotopes']):
        raise ValueError('the specified spin does not exist')

    if spin_system['inter']['coordinates'][n] is None:
        raise ValueError('the specified spin does not have coordinates')
