"""
Returns the components of the two-spin triplet state; both
particles must be spin-1/2.

Syntax:

    TU, T0, TD = triplet(spin_system, spin_a, spin_b)

Parameters:

    spin_a    - the number of the first spin in the
                triplet state (0-based index)

    spin_b    - the number of the second spin in the
                triplet state (0-based index)

Outputs:

    TU, T0, TD  - density matrices (Hilbert space) or
                  state vectors (Liouville space) of
                  TU, T0, and TD projections

Translated from triplet.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=triplet.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state


def triplet(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
) -> tuple[np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix]:
    """Returns the components of the two-spin triplet state."""

    # Check consistency
    _grumble(spin_system, spin_a, spin_b)

    # Build the component operators
    EE = state(spin_system, ['E', 'E'], [spin_a, spin_b])
    ZE = state(spin_system, ['Lz', 'E'], [spin_a, spin_b])
    EZ = state(spin_system, ['E', 'Lz'], [spin_a, spin_b])
    XX = state(spin_system, ['Lx', 'Lx'], [spin_a, spin_b])
    YY = state(spin_system, ['Ly', 'Ly'], [spin_a, spin_b])
    ZZ = state(spin_system, ['Lz', 'Lz'], [spin_a, spin_b])

    # Build the triplet states
    # up
    TU = EE / 4 + (ZE + EZ) / 2 + ZZ
    # middle
    T0 = EE / 4 + XX + YY - ZZ
    # down
    TD = EE / 4 - (ZE + EZ) / 2 + ZZ

    return TU, T0, TD


def _grumble(spin_system: dict, spin_a: int, spin_b: int) -> None:
    """Input validation for triplet."""
    if (
        not isinstance(spin_a, (int, np.integer))
        or not isinstance(spin_b, (int, np.integer))
        or spin_a < 0
        or spin_b < 0
        or spin_a == spin_b
    ):
        raise ValueError('spin indices must be different non-negative integers.')
    if spin_a >= spin_system['comp']['nspins'] or spin_b >= spin_system['comp']['nspins']:
        raise ValueError('spin index exceeds the number of spins.')
    if spin_system['comp']['mults'][spin_a] != 2 or spin_system['comp']['mults'][spin_b] != 2:
        raise ValueError('both particles must have spin 1/2.')


# Everybody in the Galaxy tries to take over the Galaxy, the
# trick is to be left alone by whoever succeeds.
#
# Rick Sanchez
