"""
Returns a two-spin singlet state; both particles must be
spin-1/2.

Syntax:

    rho = singlet(spin_system, spin_a, spin_b)

Parameters:

    spin_a  - the number of the first spin in the
              singlet state (0-based index)

    spin_b  - the number of the second spin in the
              singlet state (0-based index)

Outputs:

    S       - a density matrix (Hilbert space) or
              a state vector (Liouville space)

Translated from singlet.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=singlet.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state


def singlet(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
) -> np.ndarray | sps.spmatrix:
    """Returns a two-spin singlet state."""

    # Check consistency
    _grumble(spin_system, spin_a, spin_b)

    # Build the component operators
    EE = state(spin_system, ['E', 'E'], [spin_a, spin_b])
    XX = state(spin_system, ['Lx', 'Lx'], [spin_a, spin_b])
    YY = state(spin_system, ['Ly', 'Ly'], [spin_a, spin_b])
    ZZ = state(spin_system, ['Lz', 'Lz'], [spin_a, spin_b])

    # Build the singlet state
    S = EE / 4 - (XX + YY + ZZ)

    return S


def _grumble(spin_system: dict, spin_a: int, spin_b: int) -> None:
    """Input validation for singlet."""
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


# Physics is, hopefully, simple. Physicists are not.
#
# Edward Teller
