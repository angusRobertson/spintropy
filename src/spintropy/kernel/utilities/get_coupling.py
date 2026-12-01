"""
Extracts the 3x3 coupling tensor between a pair of spins
back from the spin_system data structure.

Syntax:

    A = get_coupling(spin_system, n, k)

Parameters:

    n, k  - indices of the two spins as they appear
            in spin_system['comp']['isotopes'] (0-based)

Outputs:

    A     - 3x3 coupling tensor in rad/s

Translated from get_coupling.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=get_coupling.m

"""

from __future__ import annotations

import numpy as np


def get_coupling(
    spin_system: dict,
    n: int,
    k: int,
) -> np.ndarray:
    """Extracts the 3x3 coupling tensor between a pair of spins."""

    # Check consistency
    _grumble(spin_system, n, k)

    # Pull forward and backward coupling
    A = spin_system['inter']['coupling']['matrix'][n][k]
    B = spin_system['inter']['coupling']['matrix'][k][n]

    # Fill in empties
    if A is None:
        A = np.zeros((3, 3))
    else:
        A = np.asarray(A, dtype=float).copy()

    if B is None:
        B = np.zeros((3, 3))
    else:
        B = np.asarray(B, dtype=float)

    # Add up
    A = A + B

    return A


def _grumble(
    spin_system: dict,
    n: int,
    k: int,
) -> None:
    """Input validation for get_coupling."""

    if 'inter' not in spin_system or 'coupling' not in spin_system['inter']:
        raise ValueError('spin_system object does not contain coupling information.')

    if (
        not np.isscalar(n)
        or not np.isreal(n)
        or n < 0
        or n != int(n)
        or not np.isscalar(k)
        or not np.isreal(k)
        or k < 0
        or k != int(k)
    ):
        raise ValueError('n and k must be non-negative real integers.')


# Единственное, что я понимаю в арбузах - это если я по
# арбузу постучала, а из него постучали в ответ, то вот
# это прям однозначно плохой арбуз.
#
# Russian internet folklore
